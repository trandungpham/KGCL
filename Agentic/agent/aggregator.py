"""
Deterministic verification aggregator (README §3.3).

Inputs:
  * the perception record,
  * the Stage A per-clue verifications (one entry per clue),
  * the Stage D algorithm-coherence judgement.

Outputs the :class:`VerifiedRecord`:
  * per-clue ``status`` from Stage A,
  * adjusted confidence per policy (confirmed=1.0×, flagged=0.5×,
    downgraded=0.25×),
  * case-level abstain flag (Stage D anomaly OR ≥3 flagged clues OR
    joint confidence floor breach).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from ..perception.record import PerceptionRecord
from .schema import (
    ChaosPredictionInput,
    ClueVerificationOutput,
    CoherenceVerificationOutput,
    VerifiedClue, VerifiedRecord,
)


# ----------------------------------------------------------------------
@dataclass
class AggregatorConfig:
    """
    Adjustment factors applied to raw_confidence per Stage A status, plus
    the abstain policy. All tunable on the val split.
    """
    factor_confirmed:  float = 1.00
    factor_flagged:    float = 0.50
    factor_downgraded: float = 0.25

    # Abstain triggers (README §3.3)
    abstain_on_incoherence: bool   = True
    flagged_threshold:      int    = 3
    joint_conf_floor:       float  = 0.40


@dataclass
class AbstainPolicy:
    """Decoupled abstain decision so callers can swap policies."""
    cfg: AggregatorConfig

    def decide(
        self,
        record:    PerceptionRecord,
        verified_clues: List[VerifiedClue],
        coherence: CoherenceVerificationOutput,
    ) -> (bool, List[str]):                # type: ignore[syntax]
        reasons: List[str] = []
        if self.cfg.abstain_on_incoherence and not coherence.coherent:
            reasons.append(f"stage_d_incoherent:{coherence.primary_anomaly or 'unspecified'}")
        n_flagged = sum(1 for c in verified_clues if c.status == "flagged")
        if n_flagged >= self.cfg.flagged_threshold:
            reasons.append(f"n_flagged={n_flagged}>={self.cfg.flagged_threshold}")
        if record.joint_min_confidence < self.cfg.joint_conf_floor:
            reasons.append(
                f"joint_min_confidence={record.joint_min_confidence:.3f}"
                f"<{self.cfg.joint_conf_floor:.3f}"
            )
        return bool(reasons), reasons


# ----------------------------------------------------------------------
def _factor(status: str, cfg: AggregatorConfig) -> float:
    if status == "confirmed":  return cfg.factor_confirmed
    if status == "flagged":    return cfg.factor_flagged
    return cfg.factor_downgraded


def aggregate_verification(
    record:    PerceptionRecord,
    stage_a:   ClueVerificationOutput,
    stage_d:   CoherenceVerificationOutput,
    *,
    cfg: Optional[AggregatorConfig] = None,
    used_llm_stage_a: bool = False,
    used_llm_stage_d: bool = False,
    extra_meta: Optional[Dict[str, object]] = None,
) -> VerifiedRecord:
    cfg = cfg or AggregatorConfig()

    # Index Stage A verdicts by name so per-clue order in the input is
    # authoritative even if the LLM emits them in a different order.
    by_name = {v.name: v for v in stage_a.clues}
    verified: List[VerifiedClue] = []
    for clue in record.clues:
        verdict = by_name.get(clue.name)
        if verdict is None:
            # LLM forgot a clue: treat as confirmed with a deterministic note.
            verdict_status = "confirmed"
            rationale = "no Stage A verdict emitted — defaulted to confirmed"
        else:
            verdict_status = verdict.status
            rationale = verdict.rationale
        adj = clue.confidence * _factor(verdict_status, cfg)
        adj = max(0.0, min(1.0, adj))
        verified.append(VerifiedClue(
            name=clue.name,
            is_present=clue.is_present,
            raw_probability=clue.raw_prob,
            raw_confidence=clue.confidence,
            threshold_applied=clue.threshold,
            status=verdict_status,
            adjusted_confidence=adj,
            rationale=rationale,
        ))

    abstain, reasons = AbstainPolicy(cfg).decide(record, verified, stage_d)

    return VerifiedRecord(
        image_id=record.image_id,
        diagnosis_label=record.diag_label,                # type: ignore[arg-type]
        diag_prob_benign=record.diag_prob_benign,
        diag_prob_malignant=record.diag_prob_malignant,
        clues=verified,
        chaos=[
            ChaosPredictionInput(
                name=c.name, raw_probability=c.raw_prob,
                raw_confidence=c.confidence, is_present=c.is_present,
            ) for c in record.chaos
        ],
        coherent=stage_d.coherent,
        primary_anomaly=stage_d.primary_anomaly,
        coherence_rationale=stage_d.rationale,
        case_abstain=abstain,
        abstain_reasons=reasons,
        used_llm_stage_a=used_llm_stage_a,
        used_llm_stage_d=used_llm_stage_d,
        meta=extra_meta or {},
    )
