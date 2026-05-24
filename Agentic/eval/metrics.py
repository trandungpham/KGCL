"""
Evaluation metrics for the verification layer (README §5).

Inputs are uniformly:

  * ``y_pred_present``  — [N, K] int 0/1, raw clue predictions
  * ``y_truth_present`` — [N, K] int 0/1, ground-truth clue annotations
  * ``y_pred_status``   — [N, K] str  "confirmed"/"flagged"/"downgraded"
                          (one per (image, clue) cell)
  * ``raw_confidence``  — [N, K] float in [0, 1]
  * ``adjusted_confidence`` — [N, K] float in [0, 1]
  * ``case_abstain``    — [N]   bool

For chaos: pass the chaos analogues. For diagnosis-level metrics see
:func:`stage_d_flag_precision`.

Per-clue F1 / flag precision / flag recall are reported per clue *and*
macro-averaged — the test split is small and aggregating hides per-clue
behaviour (README §5.6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------
def _f1(tp: int, fp: int, fn: int) -> float:
    return float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")


def per_clue_f1(
    y_pred_present:  np.ndarray,
    y_truth_present: np.ndarray,
    clue_names:      Sequence[str],
    *,
    confirmed_only_mask: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    Per-clue F1 between predicted presence and truth.

    When ``confirmed_only_mask`` is provided ([N, K] bool), only cells
    where the agent left the clue ``confirmed`` are counted. That is the
    "F1 after flagging" view from README §5.2.
    """
    out: Dict[str, float] = {}
    for k, name in enumerate(clue_names):
        if confirmed_only_mask is not None:
            keep = confirmed_only_mask[:, k].astype(bool)
        else:
            keep = np.ones(y_pred_present.shape[0], dtype=bool)
        if keep.sum() == 0:
            out[name] = float("nan"); continue
        p = y_pred_present[keep, k].astype(int)
        t = y_truth_present[keep, k].astype(int)
        tp = int(((p == 1) & (t == 1)).sum())
        fp = int(((p == 1) & (t == 0)).sum())
        fn = int(((p == 0) & (t == 1)).sum())
        out[name] = _f1(tp, fp, fn)
    out["__macro__"] = float(np.nanmean([v for v in out.values() if not np.isnan(v)]))
    return out


# ----------------------------------------------------------------------
def flag_precision(
    y_pred_status:   np.ndarray,
    y_pred_present:  np.ndarray,
    y_truth_present: np.ndarray,
) -> Dict[str, float]:
    """
    Of the (image, clue) cells the agent flagged or downgraded, what
    fraction were actually wrong?

    A prediction is "wrong" if y_pred_present[i,k] != y_truth_present[i,k].
    """
    flagged_mask = np.isin(y_pred_status, ("flagged", "downgraded"))
    wrong_mask   = y_pred_present != y_truth_present
    n_flag = int(flagged_mask.sum())
    n_flag_and_wrong = int((flagged_mask & wrong_mask).sum())
    n_wrong = int(wrong_mask.sum())
    return {
        "flag_rate":          float(flagged_mask.mean()),
        "n_flagged":          n_flag,
        "n_wrong":            n_wrong,
        "precision":          float(n_flag_and_wrong / n_flag) if n_flag else float("nan"),
        "recall":             float(n_flag_and_wrong / n_wrong) if n_wrong else float("nan"),
    }


def flag_recall(y_pred_status, y_pred_present, y_truth_present) -> float:
    return flag_precision(y_pred_status, y_pred_present, y_truth_present)["recall"]


# ----------------------------------------------------------------------
def expected_calibration_error(
    confidences:  np.ndarray,   # [N, K] in [0, 1]
    correctness:  np.ndarray,   # [N, K] {0, 1}
    n_bins: int = 15,
) -> float:
    """Equal-width-bin ECE over flattened (image, clue) cells."""
    conf = np.asarray(confidences).reshape(-1).astype(np.float64)
    correct = np.asarray(correctness).reshape(-1).astype(np.float64)
    if conf.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf <= hi if hi == bins[-1] else conf < hi)
        if not mask.any():
            continue
        ece += (mask.sum() / conf.size) * abs(conf[mask].mean() - correct[mask].mean())
    return float(ece)


def brier_score(confidences: np.ndarray, correctness: np.ndarray) -> float:
    c = np.asarray(confidences).reshape(-1).astype(np.float64)
    t = np.asarray(correctness).reshape(-1).astype(np.float64)
    if c.size == 0:
        return float("nan")
    return float(np.mean((c - t) ** 2))


# ----------------------------------------------------------------------
def selective_clue_f1_curve(
    y_pred_present:  np.ndarray,
    y_truth_present: np.ndarray,
    adjusted_confidence: np.ndarray,
    *,
    coverage_grid: Sequence[float] = tuple(np.linspace(0.1, 1.0, 19)),
) -> List[Tuple[float, float]]:
    """
    Selective F1: at coverage c, keep the c-fraction of (image, clue)
    cells with the highest adjusted confidence and compute micro-F1 on
    those.
    """
    confs = adjusted_confidence.reshape(-1)
    preds = y_pred_present.reshape(-1).astype(int)
    truth = y_truth_present.reshape(-1).astype(int)

    order = np.argsort(-confs)             # high confidence first
    n = len(order)
    curve: List[Tuple[float, float]] = []
    for cov in coverage_grid:
        keep_n = max(1, int(round(cov * n)))
        idx = order[:keep_n]
        p = preds[idx]; t = truth[idx]
        tp = int(((p == 1) & (t == 1)).sum())
        fp = int(((p == 1) & (t == 0)).sum())
        fn = int(((p == 0) & (t == 1)).sum())
        curve.append((float(cov), _f1(tp, fp, fn)))
    return curve


# ----------------------------------------------------------------------
def stage_d_flag_precision(
    case_abstain:    np.ndarray,   # [N] bool
    diag_correct:    np.ndarray,   # [N] bool — diagnosis correct vs. truth
) -> Dict[str, float]:
    """
    Of cases the verifier flagged at the case level (Stage D anomaly OR
    aggregated flag floor breach), what fraction had a wrong perception
    diagnosis?
    """
    abstain = np.asarray(case_abstain, dtype=bool)
    wrong   = ~np.asarray(diag_correct, dtype=bool)
    n_abs = int(abstain.sum())
    n_wrong_abs = int((abstain & wrong).sum())
    return {
        "case_flag_rate":        float(abstain.mean()),
        "n_case_flagged":        n_abs,
        "case_flag_precision":   float(n_wrong_abs / n_abs) if n_abs else float("nan"),
        "n_wrong":               int(wrong.sum()),
        "case_flag_recall":      float(n_wrong_abs / int(wrong.sum())) if wrong.any() else float("nan"),
        "selective_diag_acc":    float((~abstain & ~wrong).sum() / max(1, int((~abstain).sum()))),
    }
