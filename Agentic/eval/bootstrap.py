"""
Stratified bootstrap confidence intervals.

The verification metrics are typically rates over (image, clue) cells or
over images. The bootstrap stratifies by clue *and* by truth class when
the metric is per-clue, otherwise by the per-image diagnosis label.
Resampling preserves the marginal proportions so per-clue F1 estimates
do not get inflated by accidentally over-representing the majority class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

import numpy as np


@dataclass
class BootstrapResult:
    point: float
    lower: float
    upper: float
    n_resamples: int

    def to_dict(self) -> Dict[str, float]:
        return {"point": self.point, "lower": self.lower, "upper": self.upper,
                "n_resamples": float(self.n_resamples)}


def bootstrap_ci(
    metric_fn:   Callable[..., float],
    *,
    n_items:     int,
    strata:      Optional[np.ndarray] = None,
    n_resamples: int = 1000,
    alpha:       float = 0.05,
    rng_seed:    int = 0,
    **metric_kwargs,
) -> BootstrapResult:
    """
    Generic stratified bootstrap.

    ``metric_fn`` receives an ``indices`` keyword (the resample's row
    indices) plus any kwargs passed through ``**metric_kwargs``. It must
    return a single float.

    When ``strata`` is given (1-D, length = ``n_items``), each unique
    stratum is resampled separately and the resamples are concatenated —
    keeps per-class proportions stable.
    """
    rng = np.random.default_rng(rng_seed)
    point = float(metric_fn(indices=np.arange(n_items), **metric_kwargs))

    if strata is not None:
        strata = np.asarray(strata)
        groups = {s: np.where(strata == s)[0] for s in np.unique(strata)}
    else:
        groups = None

    estimates = []
    for _ in range(n_resamples):
        if groups is None:
            idx = rng.integers(0, n_items, size=n_items)
        else:
            parts = [rng.choice(g, size=len(g), replace=True) for g in groups.values()]
            idx = np.concatenate(parts)
        try:
            estimates.append(float(metric_fn(indices=idx, **metric_kwargs)))
        except Exception:
            estimates.append(float("nan"))

    estimates = np.asarray([e for e in estimates if not np.isnan(e)])
    if estimates.size == 0:
        return BootstrapResult(point=point, lower=float("nan"),
                               upper=float("nan"), n_resamples=n_resamples)
    lower = float(np.quantile(estimates, alpha / 2))
    upper = float(np.quantile(estimates, 1.0 - alpha / 2))
    return BootstrapResult(point=point, lower=lower, upper=upper, n_resamples=n_resamples)
