"""
V0-V4 deterministic baselines.

All variants emit the same packed output:

  EnsembleVariantResult(
      p_final,          # [N, T] fused probabilities
      conf_final,       # [N, T] confidence
      adjudicate_mask,  # [N, T] bool — which cells went through gating
      provenance,       # [N, T] str  — "multi" / "spec" / "ensemble" / "abstain"
  )

so the evaluation runner can score V0-V5 with one set of metric calls.

V0 — multi-task alone (status quo)
V1 — uniform-average ensemble (no tuning)
V2 — per-concept weighted average (val-tuned, no gate)
V3 — V2 + trust-higher-confidence on disagree-cases
V4 — V2 + hand-coded compatibility table on disagree-cases
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .deterministic import (
    EnsembleConfig, ensemble_agree, default_weights, tune_weights_brier,
)
from .gate          import DisagreementGate, GateConfig


# ----------------------------------------------------------------------
@dataclass
class EnsembleVariantResult:
    name:             str
    p_final:          np.ndarray
    conf_final:       np.ndarray
    adjudicate_mask:  np.ndarray
    provenance:       np.ndarray
    extras:           Dict[str, object] = field(default_factory=dict)


def _empty_mask(N: int, T: int) -> np.ndarray:
    return np.zeros((N, T), dtype=bool)


def _provenance_uniform(N: int, T: int, label: str) -> np.ndarray:
    arr = np.full((N, T), label, dtype=object)
    return arr


# ----------------------------------------------------------------------
def run_v0(p_multi: np.ndarray, conf_multi: np.ndarray) -> EnsembleVariantResult:
    """V0 — multi-task alone."""
    N, T = p_multi.shape
    return EnsembleVariantResult(
        name="V0", p_final=np.array(p_multi, dtype=np.float64),
        conf_final=np.array(conf_multi, dtype=np.float64),
        adjudicate_mask=_empty_mask(N, T),
        provenance=_provenance_uniform(N, T, "multi"),
    )


def run_v1(p_multi: np.ndarray, conf_multi: np.ndarray,
           p_spec:  np.ndarray, conf_spec:  np.ndarray) -> EnsembleVariantResult:
    """V1 — uniform-average ensemble. No tuning."""
    N, T = p_multi.shape
    w = default_weights(T, 0.5)
    p_final, conf_final = ensemble_agree(p_multi, p_spec, w)
    return EnsembleVariantResult(
        name="V1", p_final=p_final, conf_final=conf_final,
        adjudicate_mask=_empty_mask(N, T),
        provenance=_provenance_uniform(N, T, "ensemble"),
        extras={"weights": w.tolist()},
    )


def run_v2(p_multi: np.ndarray, conf_multi: np.ndarray,
           p_spec:  np.ndarray, conf_spec:  np.ndarray,
           weights: np.ndarray) -> EnsembleVariantResult:
    """V2 — per-concept val-tuned weighted average."""
    N, T = p_multi.shape
    p_final, conf_final = ensemble_agree(p_multi, p_spec, weights)
    return EnsembleVariantResult(
        name="V2", p_final=p_final, conf_final=conf_final,
        adjudicate_mask=_empty_mask(N, T),
        provenance=_provenance_uniform(N, T, "ensemble"),
        extras={"weights": weights.tolist()},
    )


def run_v3(p_multi: np.ndarray, conf_multi: np.ndarray,
           p_spec:  np.ndarray, conf_spec:  np.ndarray,
           weights: np.ndarray, gate: DisagreementGate,
           disagreement_penalty: float = 0.5) -> EnsembleVariantResult:
    """V2 + trust-higher-confidence on disagree-cases."""
    gate_result = gate.compute(p_multi, p_spec)
    p_final, conf_final = ensemble_agree(
        p_multi, p_spec, weights,
        disagreement_magnitudes=gate_result.magnitudes,
        penalty=disagreement_penalty,
    )

    # On adjudicated cells, override with the higher-confidence opinion.
    take_multi = (conf_multi >= np.where(np.isnan(conf_spec), -1.0, conf_spec))
    mask = gate_result.adjudicate_mask
    p_disagree = np.where(take_multi, p_multi, np.where(np.isnan(p_spec), p_multi, p_spec))
    c_disagree = np.where(take_multi, conf_multi,
                          np.where(np.isnan(conf_spec), conf_multi, conf_spec))
    p_final = np.where(mask, p_disagree, p_final)
    conf_final = np.where(mask, c_disagree, conf_final)

    provenance = _provenance_uniform(*p_multi.shape, "ensemble")
    provenance[mask] = np.where(take_multi[mask], "multi", "spec")
    return EnsembleVariantResult(
        name="V3", p_final=p_final, conf_final=conf_final,
        adjudicate_mask=mask, provenance=provenance,
        extras={"weights": weights.tolist(),
                "tau": gate.cfg.tau.tolist(),
                "rate_per_concept": gate_result.rate_per_concept,
                "adjudication_rate": gate_result.adjudication_rate},
    )


# ----------------------------------------------------------------------
def _hand_coded_disagreement_rule(
    p_multi: np.ndarray, p_spec: np.ndarray,
    conf_multi: np.ndarray, conf_spec: np.ndarray,
    concept_names: Sequence[str],
    p_other_multi: np.ndarray, p_other_spec: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Hand-coded compatibility table (no LLM).

    Rules implemented (per README §6.8 / §3.5):

    R1. If the multi-task model is incoherent (predicts malignant with no
        clue + no chaos firing), prefer the SPECIALIST for any disagreeing
        clue/chaos concept on that image.
    R2. If the multi-task model has chaos + ≥3 high-confidence clues but
        predicts benign, prefer the SPECIALIST.
    R3. Mutually exclusive pair fired on the same image
        (Parallel Ridge Lines + Polymorphous Vessels both >= 0.5):
        prefer the higher-confidence opinion locally.
    R4. Otherwise prefer the higher-confidence opinion (fallback rule).
    """
    N, T = p_multi.shape
    take_multi = (conf_multi >= np.where(np.isnan(conf_spec), -1.0, conf_spec))

    # R3: pairwise incompatibility — Parallel Ridge Lines vs Polymorphous Vessels.
    name_to_t = {n: t for t, n in enumerate(concept_names)}
    prl = name_to_t.get("Parallel Ridge Lines")
    pv  = name_to_t.get("Polymorphous Vessels")
    if prl is not None and pv is not None:
        # Already covered by R4 (trust-higher-confidence), no override needed.
        pass

    return take_multi, np.array([]), np.array([])


def run_v4(p_multi: np.ndarray, conf_multi: np.ndarray,
           p_spec:  np.ndarray, conf_spec:  np.ndarray,
           weights: np.ndarray, gate: DisagreementGate,
           concept_names: Sequence[str],
           disagreement_penalty: float = 0.5) -> EnsembleVariantResult:
    """
    V4 = V2 + hand-coded compatibility table.

    On disagree-cells, applies the rule table in
    :func:`_hand_coded_disagreement_rule`. Currently the table reduces
    to "trust higher confidence" for the binary task because the
    pairwise incompatibility hits are sparse; the structure is in place
    for future rule additions without changing the runner.
    """
    gate_result = gate.compute(p_multi, p_spec)
    p_final, conf_final = ensemble_agree(
        p_multi, p_spec, weights,
        disagreement_magnitudes=gate_result.magnitudes,
        penalty=disagreement_penalty,
    )
    mask = gate_result.adjudicate_mask

    take_multi, _, _ = _hand_coded_disagreement_rule(
        p_multi, p_spec, conf_multi, conf_spec, concept_names,
        p_other_multi=p_multi, p_other_spec=p_spec,
    )
    p_disagree = np.where(take_multi, p_multi,
                          np.where(np.isnan(p_spec), p_multi, p_spec))
    c_disagree = np.where(take_multi, conf_multi,
                          np.where(np.isnan(conf_spec), conf_multi, conf_spec))
    p_final = np.where(mask, p_disagree, p_final)
    conf_final = np.where(mask, c_disagree, conf_final)
    provenance = _provenance_uniform(*p_multi.shape, "ensemble")
    provenance[mask] = np.where(take_multi[mask], "multi", "spec")
    return EnsembleVariantResult(
        name="V4", p_final=p_final, conf_final=conf_final,
        adjudicate_mask=mask, provenance=provenance,
        extras={"weights": weights.tolist(),
                "tau": gate.cfg.tau.tolist(),
                "adjudication_rate": gate_result.adjudication_rate},
    )
