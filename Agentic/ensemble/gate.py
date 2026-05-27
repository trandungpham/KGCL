"""
Per-concept disagreement gate (README §3.3).

For every (image, concept) cell we compute
``d_i = |p_multi_i - p_spec_i|`` and emit a boolean mask
``adjudicate_i = d_i > tau_i`` with per-concept thresholds tuned on val.

The tuning objective is "achieve a target overall adjudication rate"
(e.g. 20% of cells trigger the LLM). The framework runs at multiple
target rates (10%, 20%, 30%) for the sensitivity analysis in §5.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


@dataclass
class GateConfig:
    """Per-concept thresholds and the optimisation knobs."""
    tau: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    concept_names: List[str] = field(default_factory=list)

    def __post_init__(self):
        if len(self.tau) and len(self.tau) != len(self.concept_names):
            raise ValueError("tau and concept_names must have the same length")

    @classmethod
    def from_uniform(cls, concept_names: Sequence[str], tau: float = 0.30) -> "GateConfig":
        return cls(tau=np.full(len(concept_names), tau, dtype=np.float32),
                   concept_names=list(concept_names))


@dataclass
class GateResult:
    """[N, T] disagreement magnitudes + boolean adjudicate mask."""
    magnitudes:       np.ndarray
    adjudicate_mask:  np.ndarray
    adjudication_rate:    float
    rate_per_concept:     Dict[str, float]


# ----------------------------------------------------------------------
class DisagreementGate:
    def __init__(self, cfg: GateConfig):
        self.cfg = cfg

    @property
    def num_concepts(self) -> int:
        return len(self.cfg.concept_names)

    # ------------------------------------------------------------------
    def compute(self, p_multi: np.ndarray, p_spec: np.ndarray) -> GateResult:
        """
        Args:
            p_multi: [N, T] multi-task probabilities.
            p_spec:  [N, T] specialist probabilities. NaN entries (missing
                     specialist) are treated as "agree" by construction.
        """
        p_multi = np.asarray(p_multi, dtype=np.float64)
        p_spec  = np.asarray(p_spec,  dtype=np.float64)
        if p_multi.shape != p_spec.shape:
            raise ValueError(f"shape mismatch {p_multi.shape} vs {p_spec.shape}")

        d = np.abs(p_multi - p_spec)
        # Missing-specialist cells: treat as agree (d=0) so they bypass
        # the LLM and use multi-task only.
        d = np.where(np.isnan(d), 0.0, d)
        tau = self.cfg.tau.astype(np.float64)[None, :]
        mask = d > tau

        rate_per_concept = {
            name: float(mask[:, t].mean())
            for t, name in enumerate(self.cfg.concept_names)
        }
        return GateResult(
            magnitudes=d, adjudicate_mask=mask,
            adjudication_rate=float(mask.mean()),
            rate_per_concept=rate_per_concept,
        )

    # ------------------------------------------------------------------
    @classmethod
    def tune_for_target_rate(
        cls,
        p_multi:       np.ndarray,
        p_spec:        np.ndarray,
        concept_names: Sequence[str],
        *,
        target_overall_rate: float = 0.20,
        per_concept: bool = True,
    ) -> "DisagreementGate":
        """
        Pick per-concept tau so that overall (N×T) adjudication rate
        equals ``target_overall_rate``.

        When ``per_concept=True``, each concept's tau is chosen to hit the
        target rate FOR THAT CONCEPT — preserves per-concept budget so
        rare clues don't dominate the LLM call count.

        When False, a single global tau is chosen.
        """
        d = np.abs(np.asarray(p_multi, dtype=np.float64)
                   - np.asarray(p_spec,  dtype=np.float64))
        d = np.where(np.isnan(d), 0.0, d)

        if per_concept:
            taus = []
            for t in range(d.shape[1]):
                col = d[:, t]
                taus.append(_quantile_for_rate(col, target_overall_rate))
            tau = np.asarray(taus, dtype=np.float32)
        else:
            tau_one = _quantile_for_rate(d.reshape(-1), target_overall_rate)
            tau = np.full(d.shape[1], tau_one, dtype=np.float32)

        return cls(GateConfig(tau=tau, concept_names=list(concept_names)))


# ----------------------------------------------------------------------
def _quantile_for_rate(d: np.ndarray, rate: float) -> float:
    """tau such that ``mean(d > tau) ≈ rate``."""
    if d.size == 0:
        return 0.5
    rate = float(np.clip(rate, 1e-6, 1.0 - 1e-6))
    # We want the (1 - rate) quantile, then nudge below it so equal-tied
    # values still trigger.
    q = np.quantile(d, 1.0 - rate)
    return float(max(q - 1e-6, 0.0))
