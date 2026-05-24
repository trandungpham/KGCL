"""
Deterministic abstention check (README section 3.3 step 7).

Triggers ``abstain=True`` whenever **any** of the following hold:

* ``max(score, 1-score) < tau_abstain`` — the blended score is too close to 0.5.
* ``min(joint_confidence) < tau_conf``   — at least one concept confidence
  is below the floor (perception-side uncertainty).
* ``retrieval_entropy > tau_entropy``   — retrieved cases disagree on the label.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class AbstainConfig:
    tau_abstain: float = 0.65
    tau_conf:    float = 0.40
    tau_entropy: float = 0.90


@dataclass
class AbstainDecision:
    abstain: bool
    reasons: List[str]
    score_margin: float
    joint_min_confidence: float
    retrieval_entropy: float


def abstain_check(
    aggregate_result,
    record,
    config: Optional[AbstainConfig] = None,
) -> AbstainDecision:
    cfg = config or AbstainConfig()
    score_margin = max(aggregate_result.score_malignant, aggregate_result.score_benign)
    joint_min = float(record.joint_min_confidence)
    retrieval_entropy = float(aggregate_result.retrieval_entropy)

    reasons: List[str] = []
    if score_margin < cfg.tau_abstain:
        reasons.append(
            f"score_margin={score_margin:.3f} < tau_abstain={cfg.tau_abstain:.3f}"
        )
    if joint_min < cfg.tau_conf:
        reasons.append(
            f"joint_min_confidence={joint_min:.3f} < tau_conf={cfg.tau_conf:.3f}"
        )
    if retrieval_entropy > cfg.tau_entropy:
        reasons.append(
            f"retrieval_entropy={retrieval_entropy:.3f} > tau_entropy={cfg.tau_entropy:.3f}"
        )

    return AbstainDecision(
        abstain=bool(reasons),
        reasons=reasons,
        score_margin=score_margin,
        joint_min_confidence=joint_min,
        retrieval_entropy=retrieval_entropy,
    )
