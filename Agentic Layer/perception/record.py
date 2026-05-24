"""
Strongly typed perception record consumed by the agent.

The record is intentionally JSON-serialisable: the agent reads it, the
retrieval index keys on its ``embedding`` field, the aggregator combines
its numeric fields, and the trace logger persists it verbatim.

Floating-point fields are stored as Python ``float`` so the JSON round-
trip is exact within IEEE-754.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class PerceptionRecord:
    """Frozen perception output for one image."""

    # Identity
    image_id: str

    # Diagnostic head
    diag_probs:  List[float]     # [P_benign, P_malignant]
    diag_label:  str             # argmax label string
    diag_margin: float           # |P_malignant - P_benign|

    # Concept heads
    clue_names:        List[str]
    clue_probs:        List[float]
    clue_present:      List[bool]      # post-threshold booleans
    clue_thresholds:   List[float]
    clue_confidence:   List[float]
    clue_area_sums:    List[float]     # summed activation per clue, in [0, 1]

    chaos_names:       List[str]
    chaos_probs:       List[float]
    chaos_present:     List[bool]
    chaos_confidence:  List[float]

    # Aggregate joint signals
    chaos_any_present: bool
    clue_count_present: int
    joint_min_confidence: float
    joint_mean_confidence: float

    # Embedding for retrieval (L2-normalised)
    embedding: List[float]
    embedding_dim: int

    # Free-form provenance — never read by the agent, useful in traces.
    meta: Dict[str, object] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "PerceptionRecord":
        return cls(**data)  # type: ignore[arg-type]

    @classmethod
    def from_json(cls, s: str) -> "PerceptionRecord":
        return cls.from_dict(json.loads(s))

    # ------------------------------------------------------------------
    # Convenience views for the agent (no learned computation)
    # ------------------------------------------------------------------
    def high_confidence_clues(self, conf_floor: float = 0.6) -> List[str]:
        return [
            name for name, present, conf
            in zip(self.clue_names, self.clue_present, self.clue_confidence)
            if present and conf >= conf_floor
        ]

    def clue_summary(self) -> List[Dict[str, object]]:
        return [
            {
                "name": name, "prob": prob, "threshold": thr,
                "present": present, "confidence": conf, "area": area,
            }
            for name, prob, thr, present, conf, area in zip(
                self.clue_names, self.clue_probs, self.clue_thresholds,
                self.clue_present, self.clue_confidence, self.clue_area_sums,
            )
        ]

    def chaos_summary(self) -> List[Dict[str, object]]:
        return [
            {"name": n, "prob": p, "present": pr, "confidence": c}
            for n, p, pr, c in zip(
                self.chaos_names, self.chaos_probs, self.chaos_present, self.chaos_confidence,
            )
        ]
