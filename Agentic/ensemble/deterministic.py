"""
Agree-path deterministic ensemble (README §3.4).

For each (image, concept) cell the fused probability is

    p_final_i = w_i * p_multi_i + (1 - w_i) * p_spec_i

with per-concept weights ``w_i`` tuned on val to minimise Brier on that
concept independently. The fused confidence carries a disagreement
penalty:

    conf_final_i = max(p_final_i, 1-p_final_i) * (1 - 0.5 * d_i)

so cells that disagreed even in the "agree" regime (i.e. ``d_i ≤ τ_i``)
receive a confidence haircut proportional to the residual disagreement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass
class EnsembleConfig:
    """Per-concept ensemble weights + per-concept decision thresholds."""
    weights:       np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    thresholds:    np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    concept_names: list = field(default_factory=list)
    disagreement_penalty: float = 0.5

    def __post_init__(self):
        if len(self.weights) and len(self.weights) != len(self.concept_names):
            raise ValueError("weights and concept_names must match in length")
        if len(self.thresholds) and len(self.thresholds) != len(self.concept_names):
            raise ValueError("thresholds and concept_names must match in length")


# ----------------------------------------------------------------------
def default_weights(num_concepts: int, w: float = 0.5) -> np.ndarray:
    """Uniform 0.5 — the V1 baseline."""
    return np.full(num_concepts, w, dtype=np.float32)


def ensemble_agree(
    p_multi:    np.ndarray,
    p_spec:     np.ndarray,
    weights:    np.ndarray,
    *,
    disagreement_magnitudes: Optional[np.ndarray] = None,
    penalty: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns ``(p_final, confidence)`` arrays shaped like the inputs.

    NaN cells in ``p_spec`` (missing specialist) fall back to ``p_multi``
    for that cell.
    """
    p_multi = np.asarray(p_multi, dtype=np.float64)
    p_spec  = np.asarray(p_spec,  dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)[None, :]
    spec_filled = np.where(np.isnan(p_spec), p_multi, p_spec)
    # If specialist is missing -> weight = 1.0 (multi-task only).
    effective_w = np.where(np.isnan(p_spec), 1.0, weights)
    p_final = effective_w * p_multi + (1.0 - effective_w) * spec_filled
    conf = np.maximum(p_final, 1.0 - p_final)
    if disagreement_magnitudes is not None:
        d = np.asarray(disagreement_magnitudes, dtype=np.float64)
        conf = conf * np.clip(1.0 - penalty * d, 0.0, 1.0)
    return p_final, conf


# ----------------------------------------------------------------------
def tune_weights_brier(
    p_multi:    np.ndarray,
    p_spec:     np.ndarray,
    y_truth:    np.ndarray,
    *,
    n_grid:    int = 21,
) -> np.ndarray:
    """
    Per-concept grid search for ``w_i`` minimising Brier on that concept.

    Falls back to ``w_i = 1.0`` (multi-task only) when the specialist's
    column is entirely NaN — i.e. that specialist was never trained.
    """
    N, T = p_multi.shape
    out  = np.zeros(T, dtype=np.float32)
    grid = np.linspace(0.0, 1.0, n_grid)
    for t in range(T):
        spec_col = p_spec[:, t]
        if np.isnan(spec_col).all():
            out[t] = 1.0
            continue
        truth_col = y_truth[:, t].astype(np.float64)
        best_w, best_b = 1.0, float("inf")
        for w in grid:
            spec_filled = np.where(np.isnan(spec_col), p_multi[:, t], spec_col)
            fused = w * p_multi[:, t] + (1 - w) * spec_filled
            b = float(np.mean((fused - truth_col) ** 2))
            if b < best_b:
                best_w, best_b = float(w), b
        out[t] = best_w
    return out


# ----------------------------------------------------------------------
def tune_thresholds(
    p_fused:    np.ndarray,
    y_truth:    np.ndarray,
    *,
    n_grid:    int = 19,
) -> np.ndarray:
    """
    Per-concept threshold grid search maximising F1 on the val split.

    Returns ``[T]`` thresholds. Used after the ensemble weights are
    tuned, on the agree-path predictions.
    """
    N, T = p_fused.shape
    out  = np.full(T, 0.5, dtype=np.float32)
    grid = np.linspace(0.05, 0.95, n_grid)
    for t in range(T):
        truth_col = y_truth[:, t].astype(int)
        if truth_col.sum() == 0 or truth_col.sum() == N:
            continue
        best_f1, best_thr = -1.0, 0.5
        for thr in grid:
            pred = (p_fused[:, t] >= thr).astype(int)
            tp = int(((pred == 1) & (truth_col == 1)).sum())
            fp = int(((pred == 1) & (truth_col == 0)).sum())
            fn = int(((pred == 0) & (truth_col == 1)).sum())
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_thr = f1, float(thr)
        out[t] = best_thr
    return out
