"""
Perception inference adapter.

Loads a Phase 3 ``AuxiliaryCalibrationModule`` checkpoint and exposes a
single function — :func:`predict_record` — that takes an image path and
returns a :class:`~perception.record.PerceptionRecord`.

The perception model is run with ``torch.inference_mode()`` and is never
touched after construction. The agent only ever sees the resulting
JSON record; it cannot reach back into the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .record import PerceptionRecord


# Imports from the existing CGCL package. They are kept inside helper
# functions so this module can still be imported even when CGCL is not
# on the path (e.g. when only the agent JSON consumer is used).

def _import_cgcl():
    from CGCL.datasets.constants import CHAOS_LABELS, CLUES_NAMES
    from CGCL.models.cgcl.multitask_module import (
        AuxiliaryCalibrationModule,
        FinetuneModule,
        MultiTaskNet,
    )
    return {
        "CHAOS_LABELS": CHAOS_LABELS,
        "CLUES_NAMES": CLUES_NAMES,
        "AuxiliaryCalibrationModule": AuxiliaryCalibrationModule,
        "FinetuneModule": FinetuneModule,
        "MultiTaskNet": MultiTaskNet,
    }


# ----------------------------------------------------------------------
# Model wrapper
# ----------------------------------------------------------------------
class PerceptionModel:
    """
    Thin wrapper around a Phase 3 (or Phase 2 fallback) checkpoint.

    Public surface is intentionally small: ``predict(image_path)`` returns
    a :class:`PerceptionRecord`. Everything else is internal.
    """

    def __init__(
        self,
        checkpoint: Union[str, Path],
        backbone_name: Optional[str] = None,
        device: Optional[str] = None,
        img_size: Optional[int] = None,
        clue_thresholds: Optional[Sequence[float]] = None,
        use_agentic_aux: Optional[bool] = None,
        num_aux_agents:       Optional[int] = None,
        aux_agent_hidden_dim: Optional[int] = None,
    ):
        cg = _import_cgcl()
        self._cg = cg

        from .checkpoint_inspect import inspect_checkpoint
        ckpt_path = Path(checkpoint)
        cfg = inspect_checkpoint(ckpt_path)

        # Caller-supplied arguments override the inspector. The inspector
        # is the source of truth otherwise so a ResNet50 ckpt does not
        # crash trying to build a ConvNeXt, and a Phase 2 ckpt does not
        # crash trying to materialise an auxiliary layer that isn't there.
        backbone_name        = backbone_name        or cfg.backbone_name
        img_size             = img_size             or cfg.img_size
        use_agentic_aux      = (use_agentic_aux      if use_agentic_aux      is not None else cfg.use_agentic_aux)
        num_aux_agents       = num_aux_agents       or cfg.num_aux_agents
        aux_agent_hidden_dim = aux_agent_hidden_dim or cfg.aux_agent_hidden_dim
        for w in cfg.warnings:
            print(f"[PerceptionModel] {w}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.img_size = img_size
        self.checkpoint_config = cfg

        # Build the matching MultiTaskNet directly and load weights into
        # it. This avoids the Phase 3 / Phase 2 module guess-and-catch.
        # ``out_indices`` differs per backbone family — ConvNeXt and Swin
        # only have 4 stages, ResNet and EfficientNet have 5 — so it must
        # come from the inspector, not from CGCL's default.
        self.model = cg["MultiTaskNet"](
            backbone_name=backbone_name,
            pretrained=False,
            num_clues=cfg.num_clues,
            num_chaos=cfg.num_chaos,
            num_diag=cfg.num_diag,
            out_indices=cfg.out_indices,
            use_agentic_aux=use_agentic_aux,
            num_aux_agents=num_aux_agents,
            aux_agent_hidden_dim=aux_agent_hidden_dim,
            img_size=img_size,
        )

        import torch as _torch
        raw = _torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        filtered = {
            (k[len("model."):] if k.startswith("model.") else k): v
            for k, v in sd.items()
        }
        missing, unexpected = self.model.load_state_dict(filtered, strict=False)
        critical_missing = [k for k in missing if not k.startswith("auxiliary_layer.")]
        if critical_missing:
            print(f"[PerceptionModel] missing keys (non-auxiliary): {critical_missing[:8]}"
                  + (" ..." if len(critical_missing) > 8 else ""))
        if unexpected:
            print(f"[PerceptionModel] unexpected keys: {unexpected[:8]}"
                  + (" ..." if len(unexpected) > 8 else ""))

        self.model._run_diagnosis_head = True
        self.model.eval()
        self.model.to(self.device)
        self.module = None  # kept for backwards compatibility; nobody reads it
        self._is_phase3 = use_agentic_aux

        if clue_thresholds is not None:
            thresholds = torch.as_tensor(clue_thresholds, dtype=torch.float32)
        elif cfg.has_clue_thresholds and cfg.clue_thresholds:
            thresholds = torch.as_tensor(cfg.clue_thresholds, dtype=torch.float32)
        elif hasattr(self.model, "clue_thresholds"):
            thresholds = self.model.clue_thresholds.detach().clone().float()
        else:
            thresholds = torch.full((cfg.num_clues,), 0.5)
        self.clue_thresholds = thresholds.cpu()

        self.clue_names = list(cg["CLUES_NAMES"])[: cfg.num_clues]
        self.chaos_names = list(cg["CHAOS_LABELS"])[: cfg.num_chaos]

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def predict(self, image_path: Union[str, Path]) -> PerceptionRecord:
        image_tensor, image_id = self._load(image_path)
        outputs = self.model(image_tensor.to(self.device))
        return perception_to_record(
            outputs,
            image_id=image_id,
            clue_thresholds=self.clue_thresholds,
            clue_names=self.clue_names,
            chaos_names=self.chaos_names,
            meta={"source_path": str(image_path)},
        )

    @torch.inference_mode()
    def predict_batch(self, image_paths: Sequence[Union[str, Path]]) -> List[PerceptionRecord]:
        tensors, ids = [], []
        for p in image_paths:
            t, image_id = self._load(p)
            tensors.append(t.squeeze(0))
            ids.append(image_id)
        batch = torch.stack(tensors, dim=0).to(self.device)
        outputs = self.model(batch)
        return [
            perception_to_record(
                {k: v[i:i + 1] if isinstance(v, torch.Tensor) else v for k, v in outputs.items()},
                image_id=image_id,
                clue_thresholds=self.clue_thresholds,
                clue_names=self.clue_names,
                chaos_names=self.chaos_names,
                meta={"source_path": str(p)},
            )
            for i, (image_id, p) in enumerate(zip(ids, image_paths))
        ]

    # ------------------------------------------------------------------
    # Image loading — minimal, matches the validation transform from
    # ``CGCL.datasets.transforms`` (center crop + normalise to [-1, 1]).
    # ------------------------------------------------------------------
    def _load(self, image_path: Union[str, Path]) -> Tuple[torch.Tensor, str]:
        import cv2
        path = Path(image_path)
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"failed to read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Center-crop short edge -> resize -> normalise to [-1, 1]
        h, w = img.shape[:2]
        s = min(h, w)
        y0 = (h - s) // 2
        x0 = (w - s) // 2
        img = img[y0:y0 + s, x0:x0 + s]
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

        arr = img.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor, path.stem


# ----------------------------------------------------------------------
# Stateless tensor -> record converter
# ----------------------------------------------------------------------
def perception_to_record(
    outputs: Dict[str, torch.Tensor],
    image_id: str,
    clue_thresholds: torch.Tensor,
    clue_names: Sequence[str],
    chaos_names: Sequence[str],
    meta: Optional[Dict[str, object]] = None,
) -> PerceptionRecord:
    """
    Convert a single-image ``MultiTaskNet`` output dict into a record.

    Expects the output tensors to have a leading batch dim of 1.
    """
    pooled = outputs.get("pooled")
    if pooled is None:
        raise KeyError(
            "outputs dict missing 'pooled' — make sure MultiTaskNet.forward "
            "returns the pooled embedding (Agentic Layer patch)."
        )
    if pooled.shape[0] != 1:
        raise ValueError(f"expected batch size 1, got {pooled.shape[0]}")

    pooled = pooled[0].detach().to(torch.float32).cpu()
    embedding = F.normalize(pooled, p=2, dim=0).numpy()

    diag_logits = outputs["diagnosis_logits"]
    if diag_logits is None:
        raise RuntimeError(
            "diagnosis_logits is None — model._run_diagnosis_head must be True."
        )
    diag_probs = F.softmax(diag_logits[0].detach().float().cpu(), dim=-1).numpy()
    # Index 1 = MEL (malignant), Index 0 = NV (benign) — see CGCL constants.
    diag_label = "malignant" if int(np.argmax(diag_probs)) == 1 else "benign"
    diag_margin = float(abs(diag_probs[1] - diag_probs[0]))

    clue_logits = outputs["clue_logits"][0].detach().float().cpu()
    clue_probs = torch.sigmoid(clue_logits).numpy()
    clue_thresholds_np = np.asarray(clue_thresholds, dtype=np.float32)
    clue_present = (clue_probs >= clue_thresholds_np).tolist()

    clue_conf = outputs["clue_confidence"][0].detach().float().cpu().numpy()

    # Area sums in [0, 1]: sigmoid of per-pixel logits, mean-pooled.
    clue_area_logits = outputs["clue_area_logits"][0].detach().float().cpu()
    area_probs = torch.sigmoid(clue_area_logits)
    clue_area_sums = area_probs.mean(dim=(-2, -1)).numpy()

    chaos_logits = outputs["chaos_logits"][0].detach().float().cpu()
    chaos_probs = torch.sigmoid(chaos_logits).numpy()
    chaos_present = (chaos_probs >= 0.5).tolist()
    chaos_conf = outputs["chaos_confidence"][0].detach().float().cpu().numpy()

    joint_conf = np.concatenate([clue_conf, chaos_conf])
    chaos_any = bool(any(chaos_present))
    clue_count = int(sum(1 for c in clue_present if c))

    return PerceptionRecord(
        image_id=str(image_id),

        diag_probs=[float(p) for p in diag_probs.tolist()],
        diag_label=diag_label,
        diag_margin=diag_margin,

        clue_names=list(clue_names),
        clue_probs=[float(p) for p in clue_probs.tolist()],
        clue_present=[bool(p) for p in clue_present],
        clue_thresholds=[float(t) for t in clue_thresholds_np.tolist()],
        clue_confidence=[float(c) for c in clue_conf.tolist()],
        clue_area_sums=[float(a) for a in clue_area_sums.tolist()],

        chaos_names=list(chaos_names),
        chaos_probs=[float(p) for p in chaos_probs.tolist()],
        chaos_present=[bool(p) for p in chaos_present],
        chaos_confidence=[float(c) for c in chaos_conf.tolist()],

        chaos_any_present=chaos_any,
        clue_count_present=clue_count,
        joint_min_confidence=float(np.min(joint_conf)),
        joint_mean_confidence=float(np.mean(joint_conf)),

        embedding=[float(v) for v in embedding.tolist()],
        embedding_dim=int(embedding.shape[0]),

        meta=meta or {},
    )


def predict_record(
    image_path: Union[str, Path],
    checkpoint: Union[str, Path],
    backbone_name: Optional[str] = None,
    device: Optional[str] = None,
    img_size: Optional[int] = None,
) -> PerceptionRecord:
    """
    One-shot convenience: load the model, run on one image, drop the model.

    ``backbone_name`` / ``img_size`` default to whatever
    :func:`agentic_layer.perception.checkpoint_inspect.inspect_checkpoint`
    recovers from the checkpoint, so callers do not have to know the
    variant up front.
    """
    model = PerceptionModel(
        checkpoint=checkpoint,
        backbone_name=backbone_name,
        device=device,
        img_size=img_size,
    )
    return model.predict(image_path)
