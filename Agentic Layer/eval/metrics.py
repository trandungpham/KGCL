"""
Evaluation metrics.

* AUROC / AUPRC for the malignant class
* Sensitivity at fixed specificity grid (80/90/95)
* Balanced accuracy
* Expected Calibration Error (15-bin equal-width)
* Selective accuracy / coverage curve (when abstention is enabled)
* Bootstrap confidence intervals on any of the above

The implementations are dependency-light: numpy + sklearn.metrics. They
intentionally accept plain numpy arrays so the same code drives every
baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
)


# ----------------------------------------------------------------------
def auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, score))


def auprc(y_true: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, score))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


# ----------------------------------------------------------------------
def sensitivity_at_specificity(
    y_true: np.ndarray,
    score: np.ndarray,
    target_specificities: Sequence[float] = (0.80, 0.90, 0.95),
) -> Dict[float, float]:
    """
    Return ``{specificity_target: sensitivity_at_that_target}``.

    Uses the ROC curve and picks the threshold whose specificity is the
    smallest one >= target_specificity. If no such threshold exists, the
    target maps to NaN.
    """
    if len(np.unique(y_true)) < 2:
        return {t: float("nan") for t in target_specificities}

    fpr, tpr, _ = roc_curve(y_true, score)
    specificities = 1.0 - fpr  # roc_curve sorts FPR ascending

    out: Dict[float, float] = {}
    for t in target_specificities:
        ok = specificities >= t
        if not ok.any():
            out[t] = float("nan")
            continue
        # Among thresholds achieving target specificity, take the maximum sensitivity.
        out[t] = float(tpr[ok].max())
    return out


# ----------------------------------------------------------------------
def expected_calibration_error(
    y_true: np.ndarray,
    score: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Equal-width binning ECE."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(score)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == bins[-1]:
            mask = (score >= lo) & (score <= hi)
        else:
            mask = (score >= lo) & (score < hi)
        if not mask.any():
            continue
        bin_conf = float(score[mask].mean())
        bin_acc  = float(y_true[mask].mean())
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)


# ----------------------------------------------------------------------
def selective_accuracy_curve(
    y_true: np.ndarray,
    score: np.ndarray,
    abstain: np.ndarray | None = None,
    coverage_grid: Sequence[float] = tuple(np.linspace(0.1, 1.0, 19)),
) -> List[Tuple[float, float]]:
    """
    Compute selective accuracy as a function of coverage.

    Coverage = fraction of cases NOT abstained on.

    When ``abstain`` is provided, the abstain mask is honoured: at each
    target coverage we pick the lowest-confidence non-abstained cases first
    to drop down to the target. When ``abstain`` is None we order purely by
    ``max(score, 1-score)`` (confidence).
    """
    n = len(y_true)
    y_pred = (score >= 0.5).astype(int)
    confidence = np.maximum(score, 1.0 - score)

    if abstain is None:
        keep_order = np.argsort(-confidence)            # high confidence first
    else:
        # Abstained cases are always dropped first; among the rest, drop
        # low-confidence cases first to reach the target coverage.
        order_key = np.where(abstain, -np.inf, confidence)
        keep_order = np.argsort(-order_key)

    curve: List[Tuple[float, float]] = []
    for cov in coverage_grid:
        keep_n = max(1, int(round(cov * n)))
        keep_idx = keep_order[:keep_n]
        acc = float((y_pred[keep_idx] == y_true[keep_idx]).mean())
        curve.append((float(cov), acc))
    return curve


# ----------------------------------------------------------------------
@dataclass
class BootstrapResult:
    point: float
    lower: float
    upper: float
    n_resamples: int

    def to_dict(self) -> Dict[str, float]:
        return {"point": self.point, "lower": self.lower,
                "upper": self.upper, "n_resamples": float(self.n_resamples)}


def bootstrap_metric(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    score: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> BootstrapResult:
    """
    Stratified bootstrap CI. ``metric_fn`` must accept ``(y_true, score)``.

    Yields a (point, lower, upper) tuple at the specified alpha.
    """
    rng = np.random.default_rng(rng_seed)
    n = len(y_true)
    point = float(metric_fn(y_true, score))

    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)

    estimates: List[float] = []
    for _ in range(n_resamples):
        if pos_idx.size == 0 or neg_idx.size == 0:
            idx = rng.integers(0, n, size=n)
        else:
            idx = np.concatenate([
                rng.choice(pos_idx, size=pos_idx.size, replace=True),
                rng.choice(neg_idx, size=neg_idx.size, replace=True),
            ])
        try:
            val = float(metric_fn(y_true[idx], score[idx]))
        except Exception:
            val = float("nan")
        estimates.append(val)

    estimates = np.asarray([e for e in estimates if not np.isnan(e)])
    if estimates.size == 0:
        return BootstrapResult(point=point, lower=float("nan"), upper=float("nan"),
                               n_resamples=n_resamples)
    lower = float(np.quantile(estimates, alpha / 2))
    upper = float(np.quantile(estimates, 1.0 - alpha / 2))
    return BootstrapResult(point=point, lower=lower, upper=upper, n_resamples=n_resamples)


# ----------------------------------------------------------------------
def per_class_breakdown(
    y_true_source: np.ndarray,    # original 7-class string labels (e.g. ['mel','nv',...])
    y_pred:        np.ndarray,    # binary predictions
    binary_truth:  np.ndarray,    # binary ground truth
) -> Dict[str, Dict[str, float]]:
    """
    Per-source-class error breakdown.

    Returns ``{class_name: {"n": ..., "accuracy": ..., "n_errors": ...}}``.
    """
    out: Dict[str, Dict[str, float]] = {}
    classes = sorted(set(str(c).upper() for c in y_true_source))
    for cls in classes:
        mask = np.asarray([str(c).upper() == cls for c in y_true_source])
        if not mask.any():
            continue
        correct = (y_pred[mask] == binary_truth[mask]).astype(int)
        out[cls] = {
            "n": int(mask.sum()),
            "accuracy": float(correct.mean()),
            "n_errors": int((1 - correct).sum()),
        }
    return out
