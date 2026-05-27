"""
SpecialistEnsemble — load 11 specialist checkpoints and emit per-concept
binary predictions for an image.

Per-concept output:

    SpecialistPrediction(name, kind, prob, confidence)

where ``prob`` is post-temperature-scaling sigmoid output and
``confidence = max(prob, 1 - prob)``.

The ensemble assumes one checkpoint per concept under a single directory
(default: ``Agentic/specialists/checkpoints/``), named after the concept
slug. Missing specialists are reported but do not crash the pipeline —
those concepts then fall back to multi-task-only in the gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .binary_specialist import BinarySpecialistModule, BinarySpecialistNet, SpecialistConfig


@dataclass
class SpecialistPrediction:
    name:        str
    kind:        str           # 'clue' or 'chaos'
    prob:        float         # P(present)
    confidence:  float         # max(p, 1-p)


# ----------------------------------------------------------------------
def _safe(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_")


def _load_specialist(path: Path, device: torch.device) -> BinarySpecialistNet:
    """Reconstruct a :class:`BinarySpecialistNet` from a saved checkpoint."""
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg_dict = raw["specialist_config"]
    cfg_dict["out_indices"] = tuple(cfg_dict["out_indices"])
    cfg = SpecialistConfig(**cfg_dict)
    net = BinarySpecialistNet(cfg)
    sd = raw["state_dict"]
    # Strip the LightningModule prefix.
    filtered = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
    net.load_state_dict(filtered, strict=False)
    net.eval().to(device)
    return net


# ----------------------------------------------------------------------
class SpecialistEnsemble:
    """
    Lazily loads every specialist found in ``ckpt_dir``.

    Public API:

      ``predict_record(image_path) -> List[SpecialistPrediction]``
      ``predict_batch(image_paths) -> List[List[SpecialistPrediction]]``

    For the 465-image dataset, predictions are typically cached after
    a single pass — see ``cache_predictions`` in
    :mod:`Agentic.ensemble.pipeline`.
    """

    def __init__(
        self,
        ckpt_dir:    Path = Path("Agentic/specialists/checkpoints"),
        device:      Optional[str] = None,
        clue_names:  Optional[Sequence[str]] = None,
        chaos_names: Optional[Sequence[str]] = None,
        img_size:    int = 224,
    ):
        if clue_names is None or chaos_names is None:
            from CGCL.datasets.constants import CHAOS_LABELS, CLUES_NAMES
            clue_names  = clue_names  or CLUES_NAMES
            chaos_names = chaos_names or CHAOS_LABELS
        self.clue_names  = list(clue_names)
        self.chaos_names = list(chaos_names)
        self.img_size = img_size

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ckpt_dir = Path(ckpt_dir)

        self.specialists: Dict[str, BinarySpecialistNet] = {}
        self.kinds:       Dict[str, str] = {}
        for name in self.clue_names:
            self._maybe_load(name, kind="clue")
        for name in self.chaos_names:
            self._maybe_load(name, kind="chaos")
        if not self.specialists:
            raise FileNotFoundError(
                f"no specialist checkpoints found under {self.ckpt_dir} — "
                "did you run train_specialist.py?"
            )

    def _maybe_load(self, name: str, kind: str) -> None:
        path = self.ckpt_dir / f"{_safe(name)}.ckpt"
        if not path.exists():
            print(f"[SpecialistEnsemble] missing specialist for {name!r} -> {path}")
            return
        try:
            self.specialists[name] = _load_specialist(path, self.device)
            self.kinds[name] = kind
        except Exception as e:
            print(f"[SpecialistEnsemble] failed to load {name!r}: {e}")

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def predict_record(self, image_path: Union[str, Path]) -> List[SpecialistPrediction]:
        tensor = self._load_image(image_path).unsqueeze(0).to(self.device)
        return [self._predict_one(name, tensor)
                for name in self.clue_names + self.chaos_names]

    @torch.inference_mode()
    def predict_batch(
        self, image_paths: Sequence[Union[str, Path]],
    ) -> List[List[SpecialistPrediction]]:
        batch = torch.stack([self._load_image(p) for p in image_paths]).to(self.device)
        out: List[List[SpecialistPrediction]] = [[] for _ in image_paths]
        for name in self.clue_names + self.chaos_names:
            net = self.specialists.get(name)
            kind = self.kinds.get(name, "clue" if name in self.clue_names else "chaos")
            if net is None:
                for i in range(len(image_paths)):
                    out[i].append(SpecialistPrediction(
                        name=name, kind=kind, prob=float("nan"), confidence=float("nan"),
                    ))
                continue
            res = net(batch)
            probs = res["prob"].detach().cpu().numpy()
            for i, p in enumerate(probs):
                out[i].append(SpecialistPrediction(
                    name=name, kind=kind, prob=float(p),
                    confidence=float(max(p, 1.0 - p)),
                ))
        return out

    def _predict_one(self, name: str, tensor: torch.Tensor) -> SpecialistPrediction:
        net = self.specialists.get(name)
        kind = self.kinds.get(name, "clue" if name in self.clue_names else "chaos")
        if net is None:
            return SpecialistPrediction(name=name, kind=kind,
                                        prob=float("nan"), confidence=float("nan"))
        p = float(net(tensor)["prob"][0].item())
        return SpecialistPrediction(name=name, kind=kind, prob=p,
                                    confidence=max(p, 1.0 - p))

    # ------------------------------------------------------------------
    def _load_image(self, image_path) -> torch.Tensor:
        import cv2
        path = Path(image_path)
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"failed to read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        img = img[y0:y0 + s, x0:x0 + s]
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        arr = img.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return torch.from_numpy(arr).permute(2, 0, 1)

    # ------------------------------------------------------------------
    @property
    def concept_names(self) -> List[str]:
        return self.clue_names + self.chaos_names

    @property
    def has_complete_coverage(self) -> bool:
        return all(n in self.specialists for n in self.concept_names)
