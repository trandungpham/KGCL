"""Disagreement gate, deterministic ensemble, V0-V4 baselines, V5 pipeline.

``run_v5`` and ``V5Config`` are imported lazily because they pull in the
adjudicator (which depends on pydantic). Code that only needs the
deterministic pipeline (V0-V4) avoids the pydantic dependency entirely.
"""

from .gate          import DisagreementGate, GateConfig, GateResult
from .deterministic import (
    EnsembleConfig, ensemble_agree, default_weights,
    tune_weights_brier, tune_thresholds,
)
from .baselines     import (
    EnsembleVariantResult, run_v0, run_v1, run_v2, run_v3, run_v4,
)


def __getattr__(name):
    if name in ("run_v5", "V5Config"):
        from .pipeline import run_v5, V5Config
        return {"run_v5": run_v5, "V5Config": V5Config}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DisagreementGate", "GateConfig", "GateResult",
    "EnsembleConfig", "ensemble_agree", "default_weights",
    "tune_weights_brier", "tune_thresholds",
    "EnsembleVariantResult",
    "run_v0", "run_v1", "run_v2", "run_v3", "run_v4", "run_v5", "V5Config",
]
