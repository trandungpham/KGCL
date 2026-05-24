"""
Deterministic score aggregator (README section 3.3 step 6).

Inputs
------
* ``P_A`` — perception diagnosis probability for the malignant class.
* Retrieved cases — similarity-weighted vote over their binary labels.
* Confidence-weighted Rosendahl-inspired prior:
    chaos present + ≥1 high-confidence clue  -> malignancy weight up
    no chaos or chaos without clues          -> benign weight up

The aggregator does **all** the arithmetic. The LLM only chose what to
retrieve; it never combines numbers directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np

from .schema import AggregateResult


@dataclass
class AggregatorConfig:
    """Tunable on validation. Defaults reflect a 60% perception / 40% retrieval blend."""
    alpha_perception: float = 0.60      # weight on P_A in the linear blend
    beta_prior:       float = 0.10      # weight on Rosendahl-inspired prior in [−1, +1]
    similarity_temperature: float = 5.0 # exponent for similarity weighting
    confidence_floor: float = 0.60      # clues below this contribute nothing to the prior
    min_retrieval: int = 1              # below this -> ignore retrieval (alpha=1.0 fallback)

    def validate(self) -> None:
        if not (0.0 <= self.alpha_perception <= 1.0):
            raise ValueError("alpha_perception must lie in [0, 1]")
        if not (-1.0 <= self.beta_prior <= 1.0):
            raise ValueError("beta_prior must lie in [-1, 1]")
        if self.similarity_temperature <= 0:
            raise ValueError("similarity_temperature must be positive")


# ----------------------------------------------------------------------
def _similarity_weighted_malignant_share(
    cases, temperature: float,
) -> Optional[float]:
    """
    Softmax-weighted share of malignant labels among retrieved cases.

    Returns ``None`` if there are no cases.
    """
    if not cases:
        return None
    sims   = np.asarray([c.similarity for c in cases], dtype=np.float64)
    labels = np.asarray([c.label_idx  for c in cases], dtype=np.float64)
    sims = sims * temperature
    sims = sims - np.max(sims)
    weights = np.exp(sims)
    weights /= weights.sum()
    return float((weights * labels).sum())


def _rosendahl_prior(record) -> float:
    """
    Return a signed prior in [-1, +1].

    +1 = strong "malignant" prior, -1 = strong "benign" prior, 0 = neutral.

    Encoding:

      * chaos present AND ≥1 high-confidence clue       -> +1
      * chaos present AND 0 high-confidence clues       -> +0.3
      * no chaos AND ≥1 high-confidence clue            -> +0.3
      * no chaos AND 0 high-confidence clues            -> -0.5
    """
    high_conf_clues = sum(
        1 for p, c in zip(record.clue_present, record.clue_confidence)
        if p and c >= 0.5
    )
    if record.chaos_any_present and high_conf_clues >= 1:
        return 1.0
    if record.chaos_any_present:
        return 0.3
    if high_conf_clues >= 1:
        return 0.3
    return -0.5


# ----------------------------------------------------------------------
def aggregate(
    record,
    retrieved_cases,
    config: Optional[AggregatorConfig] = None,
) -> AggregateResult:
    """
    Combine perception + retrieval + prior into a single calibrated score.

    The returned score is the probability of the malignant class in [0, 1].
    """
    cfg = config or AggregatorConfig()
    cfg.validate()

    p_a = float(record.diag_probs[1])
    retrieval_score = _similarity_weighted_malignant_share(
        retrieved_cases, cfg.similarity_temperature,
    )

    if retrieval_score is None or len(retrieved_cases) < cfg.min_retrieval:
        retrieval_score_effective = p_a       # falls back to perception
        alpha = 1.0
    else:
        retrieval_score_effective = retrieval_score
        alpha = cfg.alpha_perception

    blended = alpha * p_a + (1.0 - alpha) * retrieval_score_effective
    prior = _rosendahl_prior(record)
    # Map prior in [-1,+1] into a centered shift around 0.5.
    shifted = blended + cfg.beta_prior * prior * (0.5 - abs(blended - 0.5))
    final = float(np.clip(shifted, 0.0, 1.0))

    # Retrieval-label entropy — used downstream for abstention.
    if retrieved_cases:
        share_mal = sum(1 for c in retrieved_cases if c.label_idx == 1) / len(retrieved_cases)
        share_ben = 1.0 - share_mal
        if share_mal in (0.0, 1.0):
            entropy = 0.0
        else:
            entropy = float(
                -share_mal * np.log2(share_mal) - share_ben * np.log2(share_ben)
            )
    else:
        entropy = 1.0  # treat empty retrieval as maximally ambiguous

    return AggregateResult(
        score_malignant=final,
        score_benign=float(1.0 - final),
        perception_score=p_a,
        retrieval_score=retrieval_score if retrieval_score is not None else float("nan"),
        prior=prior,
        alpha=alpha,
        retrieval_entropy=entropy,
        retrieved_count=len(retrieved_cases),
    )
