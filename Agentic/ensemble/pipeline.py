"""
V5 end-to-end pipeline (the proposed system).

For each image:

1. Read ``p_multi`` / ``conf_multi`` from the perception record and
   ``p_spec`` / ``conf_spec`` from the cached specialist predictions.
2. Compute disagreement magnitudes; mask cells where ``d_i > τ_i``.
3. Agree-cells: weighted average + disagreement penalty (the V2 path).
4. Disagree-cells: one LLM adjudication per concept. The LLM picks
   ``multi`` / ``spec`` / ``abstain``; the deterministic safety net runs
   on schema-violation.
5. Pack into the same :class:`EnsembleVariantResult` shape as V0-V4.

This module does NOT load images and does NOT call the perception or
specialist models — it operates on pre-computed probability arrays so
the eval driver can run V0-V5 with one set of inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..adjudicator.adjudicator import Adjudicator, AdjudicatorConfig
from ..adjudicator.llm_client  import LLMCallable, StrictJSONLLMClient
from ..adjudicator.schema      import AdjudicationInput, ConceptOpinion
from .baselines     import EnsembleVariantResult, _provenance_uniform
from .deterministic import ensemble_agree
from .gate          import DisagreementGate


@dataclass
class V5Config:
    disagreement_penalty: float = 0.5
    llm_model_name: Optional[str] = None
    trace_dir:      Optional[str] = None
    extra_meta: Dict[str, object] = field(default_factory=dict)


def _build_payload(
    image_ids:    Sequence[str],
    i:            int,
    target_t:     int,
    concept_names: Sequence[str],
    concept_kinds: Sequence[str],
    p_multi:    np.ndarray, conf_multi: np.ndarray,
    p_spec:     np.ndarray, conf_spec:  np.ndarray,
    diag_label: Sequence[str], diag_prob: Sequence[float],
    d:          np.ndarray,
) -> AdjudicationInput:
    opinions: List[ConceptOpinion] = []
    for t, (name, kind) in enumerate(zip(concept_names, concept_kinds)):
        ps = p_spec[i, t]; cs = conf_spec[i, t]
        if np.isnan(ps):
            # Missing specialist for this concept — present as agreement
            # at the multi-task opinion so the LLM has well-defined
            # numbers but can see it cannot resolve via the specialist.
            ps, cs = float(p_multi[i, t]), float(conf_multi[i, t])
        opinions.append(ConceptOpinion(
            name=name, kind=kind,
            p_multi=float(p_multi[i, t]), conf_multi=float(conf_multi[i, t]),
            p_spec=float(ps),             conf_spec=float(cs),
            disagreement=float(d[i, t]),
            is_under_adjudication=(t == target_t),
        ))
    return AdjudicationInput(
        image_id=str(image_ids[i]),
        diagnosis_label=("malignant" if str(diag_label[i]) == "malignant" else "benign"),
        diagnosis_probability=float(diag_prob[i]),
        concept_under_adjudication=concept_names[target_t],
        all_concepts=opinions,
    )


# ----------------------------------------------------------------------
def run_v5(
    image_ids:   Sequence[str],
    p_multi:     np.ndarray,
    conf_multi:  np.ndarray,
    p_spec:      np.ndarray,
    conf_spec:   np.ndarray,
    diag_label:  Sequence[str],
    diag_prob:   Sequence[float],
    *,
    concept_names: Sequence[str],
    concept_kinds: Sequence[str],
    weights:       np.ndarray,
    gate:          DisagreementGate,
    llm:           LLMCallable,
    cfg:           Optional[V5Config] = None,
) -> EnsembleVariantResult:
    cfg = cfg or V5Config()
    N, T = p_multi.shape
    client = StrictJSONLLMClient(llm=llm, model_name=cfg.llm_model_name)
    adjudicator = Adjudicator(
        client=client,
        cfg=AdjudicatorConfig(
            trace_dir=cfg.trace_dir, llm_model=cfg.llm_model_name,
        ),
    )

    # 1. Compute the agree-path baseline.
    gate_result = gate.compute(p_multi, p_spec)
    p_final, conf_final = ensemble_agree(
        p_multi, p_spec, weights,
        disagreement_magnitudes=gate_result.magnitudes,
        penalty=cfg.disagreement_penalty,
    )
    provenance = _provenance_uniform(N, T, "ensemble")
    decisions_table: Dict[tuple, dict] = {}

    # 2. For every adjudicated cell, run one LLM call.
    n_calls = 0
    for i in range(N):
        for t in range(T):
            if not gate_result.adjudicate_mask[i, t]:
                continue
            payload = _build_payload(
                image_ids, i, t, concept_names, concept_kinds,
                p_multi, conf_multi, p_spec, conf_spec,
                diag_label, diag_prob, gate_result.magnitudes,
            )
            decision = adjudicator.adjudicate(payload)
            n_calls += 1
            p_final[i, t]    = decision.applied_prob
            conf_final[i, t] = decision.applied_conf
            provenance[i, t] = (decision.choice
                                if decision.choice in ("multi", "spec")
                                else "abstain")
            decisions_table[(image_ids[i], concept_names[t])] = decision.model_dump()

    return EnsembleVariantResult(
        name="V5",
        p_final=p_final, conf_final=conf_final,
        adjudicate_mask=gate_result.adjudicate_mask,
        provenance=provenance,
        extras={
            "weights":            weights.tolist(),
            "tau":                gate.cfg.tau.tolist(),
            "adjudication_rate":  gate_result.adjudication_rate,
            "rate_per_concept":   gate_result.rate_per_concept,
            "n_llm_calls":        n_calls,
            "decisions":          decisions_table,
            "llm_model_name":     cfg.llm_model_name,
        },
    )
