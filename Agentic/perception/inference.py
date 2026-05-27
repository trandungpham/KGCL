"""
Perception inference adapter.

The verification agent reads :class:`PerceptionRecord` objects — never the
image, never the raw tensors. ``PerceptionModel`` loads the Phase 3
checkpoint, runs one image (or a batch), and converts tensor outputs to
records.

Architecture detection is delegated to
:func:`Agentic.perception.checkpoint_inspect.inspect_checkpoint`, so
ConvNeXt / Swin / ResNet / EfficientNet / ViT / DeiT3 checkpoints all
load without the caller specifying ``--backbone_name``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint_inspect import CheckpointConfig, inspect_checkpoint
from .record             import ChaosPrediction, CluePrediction, PerceptionRecord


def _import_cgcl():
    """Imports kept inside a function so this module can be imported even
    when CGCL is not on the path (e.g. when only the JSON consumer runs)."""
    from CGCL.datasets.constants import CHAOS_LABELS, CLUES_NAMES
    from CGCL.models.cgcl.multitask_module import MultiTaskNet
    return {"CHAOS_LABELS": CHAOS_LABELS, "CLUES_NAMES": CLUES_NAMES, "MultiTaskNet": MultiTaskNet}


# ----------------------------------------------------------------------
class PerceptionModel:
    """Frozen perception loader. Public surface: ``predict(image_path)``."""

    def __init__(
        self,
        checkpoint:       Union[str, Path],
        device:           Optional[str] = None,
        backbone_name:    Optional[str] = None,
        img_size:         Optional[int] = None,
        use_agentic_aux:  Optional[bool] = None,
        num_aux_agents:   Optional[int] = None,
        aux_agent_hidden_dim: Optional[int] = None,
        clue_thresholds:  Optional[Sequence[float]] = None,
    ):
        cg = _import_cgcl()
        self._cg = cg

        ckpt_path = Path(checkpoint)
        cfg: CheckpointConfig = inspect_checkpoint(ckpt_path)
        for w in cfg.warnings:
            print(f"[PerceptionModel] {w}")

        backbone_name        = backbone_name        or cfg.backbone_name
        img_size             = img_size             or cfg.img_size
        use_agentic_aux      = use_agentic_aux      if use_agentic_aux      is not None else cfg.use_agentic_aux
        num_aux_agents       = num_aux_agents       or cfg.num_aux_agents
        aux_agent_hidden_dim = aux_agent_hidden_dim or cfg.aux_agent_hidden_dim

        self.checkpoint_config = cfg
        self.img_size = img_size
        self.device   = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = cg["MultiTaskNet"](
            backbone_name=backbone_name, pretrained=False,
            num_clues=cfg.num_clues, num_chaos=cfg.num_chaos, num_diag=cfg.num_diag,
            out_indices=cfg.out_indices,
            use_agentic_aux=use_agentic_aux,
            num_aux_agents=num_aux_agents,
            aux_agent_hidden_dim=aux_agent_hidden_dim,
            img_size=img_size,
        )

        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        filtered = {(k[len("model."):] if k.startswith("model.") else k): v
                    for k, v in sd.items()}
        missing, unexpected = self.model.load_state_dict(filtered, strict=False)
        critical_missing = [k for k in missing if not k.startswith("auxiliary_layer.")]
        if critical_missing:
            print(f"[PerceptionModel] missing keys (non-aux): {critical_missing[:6]}"
                  + (" ..." if len(critical_missing) > 6 else ""))
        if unexpected:
            print(f"[PerceptionModel] unexpected keys: {unexpected[:6]}"
                  + (" ..." if len(unexpected) > 6 else ""))

        self.model._run_diagnosis_head = True
        self.model.eval()
        self.model.to(self.device)

        if clue_thresholds is not None:
            th = torch.as_tensor(clue_thresholds, dtype=torch.float32)
        elif cfg.has_clue_thresholds and cfg.clue_thresholds:
            th = torch.as_tensor(cfg.clue_thresholds, dtype=torch.float32)
        elif hasattr(self.model, "clue_thresholds"):
            th = self.model.clue_thresholds.detach().clone().float()
        else:
            th = torch.full((cfg.num_clues,), 0.5)
        self.clue_thresholds = th.cpu()

        self.clue_names  = list(cg["CLUES_NAMES"])[:cfg.num_clues]
        self.chaos_names = list(cg["CHAOS_LABELS"])[:cfg.num_chaos]

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def predict(self, image_path: Union[str, Path]) -> PerceptionRecord:
        tensor, image_id = self._load(image_path)
        outputs = self.model(tensor.to(self.device))
        return perception_to_record(
            outputs, image_id=image_id,
            clue_thresholds=self.clue_thresholds,
            clue_names=self.clue_names, chaos_names=self.chaos_names,
            meta={"source_path": str(image_path)},
        )

    @torch.inference_mode()
    def predict_batch(self, image_paths: Sequence[Union[str, Path]]) -> List[PerceptionRecord]:
        tensors, ids, paths = [], [], []
        for p in image_paths:
            t, image_id = self._load(p)
            tensors.append(t.squeeze(0)); ids.append(image_id); paths.append(p)
        batch = torch.stack(tensors).to(self.device)
        outputs = self.model(batch)
        records: List[PerceptionRecord] = []
        for i, (image_id, p) in enumerate(zip(ids, paths)):
            slice_out = {k: (v[i:i+1] if isinstance(v, torch.Tensor) else v) for k, v in outputs.items()}
            records.append(perception_to_record(
                slice_out, image_id=image_id,
                clue_thresholds=self.clue_thresholds,
                clue_names=self.clue_names, chaos_names=self.chaos_names,
                meta={"source_path": str(p)},
            ))
        return records

    # ------------------------------------------------------------------
    def _load(self, image_path):
        """Mirror the val/test pipeline used during training (see
        ``CGCL/datasets/transforms.SpatialClueDataTransforms`` with
        ``is_train=False``): BGR2RGB -> PIL -> pad-if-smaller-than-crop
        -> center-crop to ``img_size`` -> ToTensor -> ImageNet-normalize.

        Any mismatch here against the training pipeline manifests as a
        large accuracy drop at load time."""
        import cv2
        from CGCL.datasets.transforms import SpatialClueDataTransforms

        if not hasattr(self, "_eval_transform") or self._eval_transform is None:
            self._eval_transform = SpatialClueDataTransforms(
                is_train=False, crop_size=self.img_size,
            )

        path = Path(image_path)
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"failed to read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        # Dummy seg + clue masks so the joint transform can run. We
        # discard them; only the image tensor is used downstream.
        dummy_seg   = np.zeros((h, w), dtype=np.float32)
        dummy_clues = np.zeros((1, h, w), dtype=np.float32)
        image_tensor, _, _ = self._eval_transform(img, dummy_seg, dummy_clues)
        return image_tensor.unsqueeze(0), path.stem


# ----------------------------------------------------------------------
def perception_to_record(
    outputs: Dict[str, torch.Tensor],
    image_id: str,
    clue_thresholds: torch.Tensor,
    clue_names:  Sequence[str],
    chaos_names: Sequence[str],
    meta: Optional[Dict[str, object]] = None,
) -> PerceptionRecord:
    pooled = outputs.get("pooled")
    if pooled is None:
        raise KeyError("outputs missing 'pooled' — patch MultiTaskNet.forward "
                       "to return it (see Agentic/docs/perception.md).")
    if pooled.shape[0] != 1:
        raise ValueError(f"expected batch size 1, got {pooled.shape[0]}")

    pooled = pooled[0].detach().float().cpu()
    embedding = F.normalize(pooled, p=2, dim=0).numpy()

    diag_logits = outputs["diagnosis_logits"]
    if diag_logits is None:
        raise RuntimeError("diagnosis_logits is None — _run_diagnosis_head must be True")
    diag_probs = F.softmax(diag_logits[0].detach().float().cpu(), dim=-1).numpy()
    diag_label = "malignant" if int(np.argmax(diag_probs)) == 1 else "benign"

    clue_probs = torch.sigmoid(outputs["clue_logits"][0].detach().float().cpu()).numpy()
    clue_thr_np = np.asarray(clue_thresholds, dtype=np.float32)
    clue_present = clue_probs >= clue_thr_np
    clue_conf = outputs["clue_confidence"][0].detach().float().cpu().numpy()
    area = torch.sigmoid(outputs["clue_area_logits"][0].detach().float().cpu())
    area_sum = area.mean(dim=(-2, -1)).numpy()

    chaos_probs = torch.sigmoid(outputs["chaos_logits"][0].detach().float().cpu()).numpy()
    chaos_present = chaos_probs >= 0.5
    chaos_conf = outputs["chaos_confidence"][0].detach().float().cpu().numpy()

    clues = [
        CluePrediction(
            name=name, raw_prob=float(p), threshold=float(t),
            is_present=bool(pr), confidence=float(c), area_sum=float(a),
        )
        for name, p, t, pr, c, a in zip(
            clue_names, clue_probs, clue_thr_np, clue_present, clue_conf, area_sum,
        )
    ]
    chaos = [
        ChaosPrediction(name=name, raw_prob=float(p),
                        is_present=bool(pr), confidence=float(c))
        for name, p, pr, c in zip(chaos_names, chaos_probs, chaos_present, chaos_conf)
    ]

    joint_conf = np.concatenate([clue_conf, chaos_conf])
    return PerceptionRecord(
        image_id=str(image_id),
        diag_prob_benign=float(diag_probs[0]),
        diag_prob_malignant=float(diag_probs[1]),
        diag_label=diag_label,
        diag_margin=float(abs(diag_probs[1] - diag_probs[0])),
        clues=clues, chaos=chaos,
        chaos_any_present=bool(any(c.is_present for c in chaos)),
        clue_count_present=int(sum(c.is_present for c in clues)),
        joint_min_confidence=float(np.min(joint_conf)),
        joint_mean_confidence=float(np.mean(joint_conf)),
        embedding=[float(v) for v in embedding.tolist()],
        embedding_dim=int(embedding.shape[0]),
        meta=meta or {},
    )


def predict_record(
    image_path: Union[str, Path],
    checkpoint: Union[str, Path],
    device: Optional[str] = None,
) -> PerceptionRecord:
    """One-shot convenience. For batch use, instantiate :class:`PerceptionModel`."""
    return PerceptionModel(checkpoint=checkpoint, device=device).predict(image_path)
