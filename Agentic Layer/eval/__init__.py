"""Evaluation, calibration, and baselines for the agentic layer."""

from .metrics import (
    auroc, auprc,
    sensitivity_at_specificity,
    expected_calibration_error,
    selective_accuracy_curve,
    bootstrap_metric,
    per_class_breakdown,
)

__all__ = [
    "auroc", "auprc",
    "sensitivity_at_specificity",
    "expected_calibration_error",
    "selective_accuracy_curve",
    "bootstrap_metric",
    "per_class_breakdown",
]
