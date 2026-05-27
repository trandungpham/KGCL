"""
Metrics for the disagreement-gated framework.

Every metric is computed over a flat ``[N, T]`` view where N is the
number of images and T = num_concepts (11 here: 9 clues + 2 chaos).

Conventions:

* ``y_prob``     [N, T] float in [0, 1] — fused predicted probabilities.
* ``y_truth``    [N, T] int {0, 1}     — ground-truth presence.
* ``thresholds`` [T]    float in [0, 1] — per-concept decision threshold
  (defaults to 0.5).
* ``mask``       [N, T] bool           — which (image, concept) cells to
  include. Used for the disagree-subset slice and selective curves.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = (2 * tp + fp + fn)
    return float((2 * tp) / denom) if denom > 0 else float("nan")


# ----------------------------------------------------------------------
def per_concept_f1(
    y_prob:    np.ndarray,
    y_truth:   np.ndarray,
    concept_names: Sequence[str],
    *,
    thresholds: Optional[np.ndarray] = None,
    mask:       Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Return ``{concept_name: f1, ..., "__macro__": macro_f1}``."""
    if thresholds is None:
        thresholds = np.full(len(concept_names), 0.5, dtype=np.float32)
    y_pred = (y_prob >= np.asarray(thresholds)[None, :]).astype(int)

    out: Dict[str, float] = {}
    for t, name in enumerate(concept_names):
        keep = mask[:, t] if mask is not None else np.ones(y_prob.shape[0], dtype=bool)
        if keep.sum() == 0:
            out[name] = float("nan"); continue
        p = y_pred[keep, t]; truth = y_truth[keep, t]
        tp = int(((p == 1) & (truth == 1)).sum())
        fp = int(((p == 1) & (truth == 0)).sum())
        fn = int(((p == 0) & (truth == 1)).sum())
        out[name] = _f1(tp, fp, fn)
    valid = [v for v in out.values() if not np.isnan(v)]
    out["__macro__"] = float(np.mean(valid)) if valid else float("nan")
    return out


def macro_f1(*args, **kwargs) -> float:
    return per_concept_f1(*args, **kwargs)["__macro__"]


# ----------------------------------------------------------------------
def expected_calibration_error(
    y_prob: np.ndarray, y_truth: np.ndarray, n_bins: int = 15,
    mask:   Optional[np.ndarray] = None,
) -> float:
    """Confidence here is ``max(p, 1-p)``; correctness is ``argmax == truth``."""
    p = y_prob if mask is None else y_prob[mask]
    t = y_truth if mask is None else y_truth[mask]
    if p.size == 0:
        return float("nan")
    conf    = np.maximum(p, 1.0 - p).reshape(-1)
    pred    = (p >= 0.5).astype(int).reshape(-1)
    correct = (pred == t.reshape(-1)).astype(np.float64)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf <= hi if hi == bins[-1] else conf < hi)
        if not m.any(): continue
        ece += (m.sum() / conf.size) * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def brier_score(y_prob: np.ndarray, y_truth: np.ndarray,
                mask: Optional[np.ndarray] = None) -> float:
    p = y_prob if mask is None else y_prob[mask]
    t = y_truth if mask is None else y_truth[mask]
    if p.size == 0:
        return float("nan")
    return float(np.mean((p.reshape(-1) - t.reshape(-1).astype(np.float64)) ** 2))


# ----------------------------------------------------------------------
def selective_f1_curve(
    y_prob:    np.ndarray,
    y_truth:   np.ndarray,
    confidence: np.ndarray,
    *,
    coverage_grid: Sequence[float] = tuple(np.linspace(0.1, 1.0, 19)),
) -> List[Tuple[float, float]]:
    """Selective F1 vs coverage. Drops the lowest-confidence cells first."""
    flat_pred = (y_prob >= 0.5).astype(int).reshape(-1)
    flat_truth = y_truth.reshape(-1).astype(int)
    flat_conf  = confidence.reshape(-1)
    order = np.argsort(-flat_conf)
    n = len(order)
    out: List[Tuple[float, float]] = []
    for cov in coverage_grid:
        k = max(1, int(round(cov * n)))
        idx = order[:k]
        p, t = flat_pred[idx], flat_truth[idx]
        tp = int(((p == 1) & (t == 1)).sum())
        fp = int(((p == 1) & (t == 0)).sum())
        fn = int(((p == 0) & (t == 1)).sum())
        out.append((float(cov), _f1(tp, fp, fn)))
    return out


# ----------------------------------------------------------------------
def disagree_subset_metrics(
    y_prob:     np.ndarray,
    y_truth:    np.ndarray,
    concept_names: Sequence[str],
    disagree_mask: np.ndarray,
) -> Dict[str, object]:
    """
    Metrics restricted to (image, concept) cells where the multi-task
    and specialist disagreed. This is the LLM's headline domain.
    """
    support = disagree_mask.sum(axis=0)
    f1 = per_concept_f1(y_prob, y_truth, concept_names, mask=disagree_mask)
    return {
        "support":    {n: int(s) for n, s in zip(concept_names, support)},
        "support_total": int(disagree_mask.sum()),
        "f1":         f1,
    }


# ----------------------------------------------------------------------
def adjudication_rate(disagree_mask: np.ndarray, concept_names: Sequence[str]) -> Dict[str, object]:
    """Fraction of (case, concept) cells that hit the adjudicator."""
    N = disagree_mask.shape[0]
    rate_per_concept = {
        name: float(disagree_mask[:, t].mean())
        for t, name in enumerate(concept_names)
    }
    cases_with_any = int((disagree_mask.any(axis=1)).sum())
    return {
        "overall_cell_rate":   float(disagree_mask.mean()),
        "rate_per_concept":    rate_per_concept,
        "cases_with_any_disagreement": cases_with_any,
        "case_rate":           float(cases_with_any / N) if N else float("nan"),
    }


# ----------------------------------------------------------------------
def abstention_informativeness(
    y_prob:    np.ndarray,
    y_truth:   np.ndarray,
    abstain_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Per the falsification criterion: per-concept error rate inside the
    abstained cells should EXCEED the error rate inside non-abstained
    cells. Returns both rates plus their difference.
    """
    pred = (y_prob >= 0.5).astype(int)
    wrong = (pred != y_truth).astype(int)
    abs_cells   = abstain_mask
    kept_cells  = ~abstain_mask
    err_abs  = float(wrong[abs_cells].mean()) if abs_cells.any() else float("nan")
    err_kept = float(wrong[kept_cells].mean()) if kept_cells.any() else float("nan")
    return {
        "err_rate_in_abstain":  err_abs,
        "err_rate_in_kept":     err_kept,
        "informativeness_gap":  (err_abs - err_kept) if not (np.isnan(err_abs) or np.isnan(err_kept)) else float("nan"),
        "n_abstain":            int(abs_cells.sum()),
        "n_kept":               int(kept_cells.sum()),
    }
