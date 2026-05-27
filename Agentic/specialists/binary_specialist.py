"""
BinarySpecialistModule — a single-concept binary classifier.

Architecture (README §3.2 / §6.4):

* **Encoder** — initialised from a Phase 1 checkpoint of the multi-task
  network (the user's choice — Phase 1 was pretrained on the
  chaos_and_clues corpus, so reusing it gives the specialist a head
  start that the multi-task fine-tune did not consume).
* **Binary head** — one `GlobalMLPHead`-style classifier emitting a
  single logit for the assigned concept.
* **Temperature scaling** — calibrated post-hoc on a held-out portion
  of the specialist's training data.

The encoder backbone is auto-detected from the checkpoint via
:func:`Agentic.perception.checkpoint_inspect.inspect_checkpoint`, so
the trained backbones (ConvNeXt / Swin / ResNet / EfficientNet /
ViT / DeiT3) all interoperate without --backbone_name on the CLI.

Two training modes:

1. ``train_specialist.py --train_csv chaos_and_clues/train.csv``
   trains on the C&C corpus only (default).
2. Pass ``--finetune_csv Annotated_data/train.csv`` to additionally
   fine-tune the head (or whole network with ``--unfreeze_all``) on
   the smaller target dataset for that one concept.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.classification import BinaryAUROC, BinaryF1Score


# ----------------------------------------------------------------------
@dataclass
class SpecialistConfig:
    """Persisted in the checkpoint so it round-trips."""
    concept_name:    str
    concept_kind:    str               # 'clue' or 'chaos'
    backbone_name:   str
    out_indices:     tuple             # auto-detected from the source ckpt
    img_size:        int = 224
    last_dim:        int = 0
    head_hidden_dim: int = 256
    head_dropout:    float = 0.2

    @property
    def label_key(self) -> str:
        """Where the dataset class looks for this specialist's label."""
        return self.concept_name


# ----------------------------------------------------------------------
class BinaryHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        # Learned temperature for post-hoc calibration; held at 1.0 during
        # training, fit on a held-out split via :meth:`calibrate_temperature`.
        self.log_temperature = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.head(pooled).squeeze(-1) / self.temperature.clamp_min(1e-4)


# ----------------------------------------------------------------------
class BinarySpecialistNet(nn.Module):
    """
    Encoder + single binary head. The encoder is shared with the
    multi-task model's architecture (same timm backbone, same
    ``features_only=True`` setup) so a Phase 1 checkpoint loads
    directly into the encoder via :meth:`load_phase1_encoder`.
    """

    def __init__(self, cfg: SpecialistConfig):
        super().__init__()
        self.cfg = cfg

        # Lazy import keeps this module loadable without CGCL.
        from CGCL.models.cgcl.multitask_module import _create_encoder
        self.encoder = _create_encoder(
            cfg.backbone_name, pretrained=False,
            out_indices=cfg.out_indices, img_size=cfg.img_size,
        )
        last_dim = self.encoder.feature_info.channels()[-1]
        cfg.last_dim = last_dim
        self.last_dim = last_dim

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.head = BinaryHead(last_dim, cfg.head_hidden_dim, cfg.head_dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encoder(x)
        last_feat = feats[-1]
        # Swin / ViT-family backbones may emit NHWC; match MultiTaskNet's
        # permute guard so we never accidentally swap H and C.
        if (last_feat.ndim == 4
                and last_feat.shape[-1] == self.last_dim
                and last_feat.shape[1] != self.last_dim):
            last_feat = last_feat.permute(0, 3, 1, 2).contiguous()
        pooled = self.global_pool(last_feat).flatten(1)
        logit  = self.head(pooled)
        return {"logit": logit, "prob": torch.sigmoid(logit), "pooled": pooled}

    # ------------------------------------------------------------------
    def load_phase1_encoder(self, ckpt_path: Path | str, *, strict: bool = False) -> None:
        """
        Load the encoder weights from a Phase 1 multi-task checkpoint.

        Only ``encoder.*`` keys are copied; the multi-task heads are
        ignored. Matches the user's spec: the C&C-pretrained Phase 1
        backbone is the specialist's starting point.
        """
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        # State-dict keys are prefixed with ``model.`` by Lightning.
        encoder_sd = {}
        for k, v in sd.items():
            kk = k[len("model."):] if k.startswith("model.") else k
            if kk.startswith("encoder."):
                encoder_sd[kk[len("encoder."):]] = v
        missing, unexpected = self.encoder.load_state_dict(encoder_sd, strict=strict)
        if unexpected:
            print(f"[BinarySpecialistNet] unexpected encoder keys: {unexpected[:4]}"
                  + (" ..." if len(unexpected) > 4 else ""))


# ----------------------------------------------------------------------
class BinarySpecialistModule(pl.LightningModule):
    """
    Lightning wrapper. Focal loss with per-specialist pos_weight handles
    the rare-clue imbalance documented in the README §6.2 sanity check.
    """

    def __init__(
        self,
        cfg: SpecialistConfig,
        *,
        phase1_ckpt: Optional[Path] = None,
        freeze_encoder: bool = True,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        focal_gamma: float = 2.0,
        pos_weight: Optional[float] = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["cfg"])
        self.cfg = cfg
        self.model = BinarySpecialistNet(cfg)
        if phase1_ckpt is not None:
            self.model.load_phase1_encoder(phase1_ckpt)
        if freeze_encoder:
            for p in self.model.encoder.parameters():
                p.requires_grad = False

        self.lr = lr
        self.weight_decay = weight_decay
        self.focal_gamma = focal_gamma
        self.register_buffer(
            "pos_weight",
            torch.tensor([pos_weight if pos_weight is not None else 1.0], dtype=torch.float32),
        )

        self.val_auroc = BinaryAUROC()
        self.val_f1    = BinaryF1Score()
        self._val_logits: List[torch.Tensor] = []
        self._val_labels: List[torch.Tensor] = []

    # ------------------------------------------------------------------
    def forward(self, x):
        return self.model(x)

    def _focal_bce(self, logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Class-balanced focal BCE: (1 - p_t)^gamma * BCE(logit, target).
        bce = F.binary_cross_entropy_with_logits(
            logit, target, pos_weight=self.pos_weight, reduction="none",
        )
        prob = torch.sigmoid(logit)
        p_t = torch.where(target.bool(), prob, 1.0 - prob).clamp_min(1e-6)
        return (((1.0 - p_t) ** self.focal_gamma) * bce).mean()

    # ------------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        logit = self.model(batch["imgs"])["logit"]
        loss = self._focal_bce(logit, batch["label"].float())
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        out = self.model(batch["imgs"])
        loss = self._focal_bce(out["logit"], batch["label"].float())
        self._val_logits.append(out["logit"].detach())
        self._val_labels.append(batch["label"].detach())
        self.val_auroc.update(out["prob"], batch["label"].int())
        self.val_f1.update((out["prob"] >= 0.5).int(), batch["label"].int())
        self.log("val_loss", loss, prog_bar=True, on_epoch=True)

    def on_validation_epoch_end(self):
        self.log("val_auroc", self.val_auroc.compute(), prog_bar=True)
        self.log("val_f1",    self.val_f1.compute(),    prog_bar=True)
        self.val_auroc.reset(); self.val_f1.reset()
        self._val_logits.clear(); self._val_labels.clear()

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.max_epochs if self.trainer is not None else 20,
            eta_min=1e-6,
        )
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1}}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def calibrate_temperature(self, val_loader, max_iter: int = 50, lr: float = 0.01) -> float:
        """
        Fit a single temperature on the held-out val set (post-training).

        Minimises NLL on the val logits w.r.t. ``log_temperature``. After
        calibration, the head emits ``logit / temperature`` so downstream
        ``sigmoid(logit)`` is calibrated.
        """
        self.eval()
        logits, labels = [], []
        for batch in val_loader:
            x = batch["imgs"].to(self.device)
            out = self.model(x)
            # We need the *raw* logit, before temperature scaling. Reverse it.
            raw = out["logit"] * self.model.head.temperature
            logits.append(raw.detach().cpu())
            labels.append(batch["label"].detach().cpu())
        logits = torch.cat(logits); labels = torch.cat(labels).float()

        log_t = self.model.head.log_temperature.detach().clone().requires_grad_(True)
        opt = torch.optim.LBFGS([log_t], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")

        def _step():
            opt.zero_grad()
            t = torch.exp(log_t).clamp_min(1e-4)
            loss = F.binary_cross_entropy_with_logits(logits / t, labels)
            loss.backward()
            return loss

        opt.step(_step)
        with torch.no_grad():
            self.model.head.log_temperature.copy_(log_t.detach())
        return float(torch.exp(self.model.head.log_temperature).item())
