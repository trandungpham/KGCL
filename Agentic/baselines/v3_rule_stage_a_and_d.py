"""
V3 — rule-based Stage A + Stage D.

Adds a hand-coded coherence check on top of V2. The coherence rules are
exactly the ones encoded in ``Agentic/agent/prompts/stage_d.txt`` so
the baseline reasons the same way the LLM is asked to.

This is the bar V6 must beat for the LLM to be justified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from ..agent.aggregator import AggregatorConfig, aggregate_verification
from ..agent.schema     import (
    ClueVerification, ClueVerificationOutput, CoherenceVerificationOutput,
    VerifiedRecord,
)
from ..perception.record import PerceptionRecord
from .v2_rule_stage_a    import v2_rule_stage_a


def _rule_based_coherence(
    record: PerceptionRecord,
    high_conf_floor: float = 0.6,
) -> CoherenceVerificationOutput:
    K = len([c for c in record.fired_clues() if c.confidence >= high_conf_floor])
    X = record.chaos_any_present
    D = record.diag_label

    primary_anomaly: Optional[str] = None
    coherent = True

    if (not X) and K == 0 and D == "malignant":
        coherent, primary_anomaly = False, "no_evidence_but_malignant"
    elif X and K >= 3 and D == "benign":
        coherent, primary_anomaly = False, "chaos_plus_clues_but_benign"
    elif (not X) and K >= 4 and D == "benign":
        coherent, primary_anomaly = False, "many_clues_no_chaos_but_benign"

    rationale = (
        f"V3 deterministic coherence: chaos_present={X}, "
        f"high_conf_clues={K}, diagnosis={D} -> "
        f"{'coherent' if coherent else f'incoherent ({primary_anomaly})'}"
    )
    return CoherenceVerificationOutput(
        coherent=coherent, primary_anomaly=primary_anomaly, rationale=rationale,
    )


@dataclass
class V3RuleStageAandD:
    tau_low_confidence: float = 0.50
    high_confidence:    float = 0.70
    cfg: Optional[AggregatorConfig] = None

    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        return v3_rule_stage_a_and_d(
            record,
            tau_low=self.tau_low_confidence,
            high_conf=self.high_confidence,
            cfg=self.cfg,
        )


def v3_rule_stage_a_and_d(
    record: PerceptionRecord, *,
    tau_low:   float = 0.50,
    high_conf: float = 0.70,
    cfg: Optional[AggregatorConfig] = None,
) -> VerifiedRecord:
    # Re-use V2's Stage A verdicts, then overlay the deterministic Stage D.
    v2_result = v2_rule_stage_a(record, tau_low=tau_low, high_conf=high_conf, cfg=cfg)
    stage_a = ClueVerificationOutput(clues=[
        ClueVerification(name=c.name, status=c.status, rationale=c.rationale)
        for c in v2_result.clues
    ])
    stage_d = _rule_based_coherence(record, high_conf_floor=high_conf)
    return aggregate_verification(record, stage_a, stage_d, cfg=cfg)
