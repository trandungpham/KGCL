"""Evaluation harness for the verification baselines V0-V7."""

from .metrics    import (
    per_clue_f1, flag_precision, flag_recall, expected_calibration_error,
    brier_score, selective_clue_f1_curve, stage_d_flag_precision,
)
from .bootstrap  import bootstrap_ci, BootstrapResult

__all__ = [
    "per_clue_f1", "flag_precision", "flag_recall",
    "expected_calibration_error", "brier_score",
    "selective_clue_f1_curve", "stage_d_flag_precision",
    "bootstrap_ci", "BootstrapResult",
]
