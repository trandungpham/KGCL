"""
Dataclass representation of one image's perception output.

The Pydantic equivalent in :mod:`Agentic.agent.schema` is what flows
through the LLM tool calls. This module gives a fast, plain-Python view
for the deterministic verifier components.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class CluePrediction:
    """One clue prediction with raw probability, threshold, confidence."""
    name:        str
    raw_prob:    float
    threshold:   float
    is_present:  bool       # raw_prob >= threshold
    confidence:  float      # Phase-3-calibrated confidence in [0, 1]
    area_sum:    float      # spatial mass in [0, 1]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class ChaosPrediction:
    name:        str
    raw_prob:    float
    is_present:  bool       # raw_prob >= 0.5
    confidence:  float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class PerceptionRecord:
    """
    Strongly typed, JSON-serialisable perception output for one image.

    The agent reads this verbatim; it never sees raw tensors and never
    sees the image. Patient metadata is excluded by construction.
    """
    image_id: str

    diag_prob_benign:    float
    diag_prob_malignant: float
    diag_label:          str         # 'benign' | 'malignant'
    diag_margin:         float       # |P_malignant - P_benign|

    clues:               List[CluePrediction]
    chaos:               List[ChaosPrediction]

    chaos_any_present:    bool
    clue_count_present:   int
    joint_min_confidence: float
    joint_mean_confidence: float

    embedding:            List[float]
    embedding_dim:        int

    meta: Dict[str, object] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        return d

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "PerceptionRecord":
        clues = [CluePrediction(**c) for c in d.get("clues",  [])]  # type: ignore[arg-type]
        chaos = [ChaosPrediction(**c) for c in d.get("chaos",  [])]  # type: ignore[arg-type]
        kw = dict(d); kw["clues"] = clues; kw["chaos"] = chaos
        return cls(**kw)  # type: ignore[arg-type]

    @classmethod
    def from_json(cls, s: str) -> "PerceptionRecord":
        return cls.from_dict(json.loads(s))

    # ------------------------------------------------------------------
    # Convenience views (no learned computation; safe to use everywhere)
    # ------------------------------------------------------------------
    def fired_clues(self) -> List[CluePrediction]:
        return [c for c in self.clues if c.is_present]

    def fired_clue_names(self) -> List[str]:
        return [c.name for c in self.fired_clues()]

    def high_confidence_fired_clues(self, floor: float = 0.6) -> List[CluePrediction]:
        return [c for c in self.fired_clues() if c.confidence >= floor]

    # ------------------------------------------------------------------
    # 11-concept view used by the disagreement-gated framework: clues
    # followed by chaos in a fixed order. p_multi[i] / conf_multi[i].
    # ------------------------------------------------------------------
    def concept_names(self) -> List[str]:
        return [c.name for c in self.clues] + [c.name for c in self.chaos]

    def p_multi_vector(self) -> List[float]:
        return [c.raw_prob for c in self.clues] + [c.raw_prob for c in self.chaos]

    def conf_multi_vector(self) -> List[float]:
        return [c.confidence for c in self.clues] + [c.confidence for c in self.chaos]

    def is_present_vector(self) -> List[bool]:
        return [c.is_present for c in self.clues] + [c.is_present for c in self.chaos]

    @property
    def num_concepts(self) -> int:
        return len(self.clues) + len(self.chaos)
