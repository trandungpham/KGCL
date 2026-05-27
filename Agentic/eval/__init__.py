"""Evaluation harness for V0-V5 disagreement-gated adjudication."""

from .bootstrap  import bootstrap_ci, BootstrapResult
from .metrics    import (
    per_concept_f1, macro_f1, expected_calibration_error, brier_score,
    selective_f1_curve, disagree_subset_metrics, adjudication_rate,
    abstention_informativeness,
)

__all__ = [
    "per_concept_f1", "macro_f1",
    "expected_calibration_error", "brier_score",
    "selective_f1_curve", "disagree_subset_metrics",
    "adjudication_rate", "abstention_informativeness",
    "bootstrap_ci", "BootstrapResult",
]
