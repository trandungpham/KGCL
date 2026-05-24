"""V1 — flag clues whose raw confidence is below a tuned threshold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..agent.aggregator import AggregatorConfig, aggregate_verification
from ..agent.schema     import (
    ClueVerification, ClueVerificationOutput, CoherenceVerificationOutput,
    VerifiedRecord,
)
from ..perception.record import PerceptionRecord


@dataclass
class V1ConfidenceThreshold:
    tau: float = 0.50            # tuned on val
    cfg: Optional[AggregatorConfig] = None

    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        return v1_confidence_threshold(record, tau=self.tau, cfg=self.cfg)


def v1_confidence_threshold(
    record: PerceptionRecord, *, tau: float = 0.50,
    cfg: Optional[AggregatorConfig] = None,
) -> VerifiedRecord:
    clues = [
        ClueVerification(
            name=c.name,
            status=("confirmed" if c.confidence >= tau else "flagged"),
            rationale=(f"V1: confidence {c.confidence:.2f} >= τ={tau:.2f}"
                       if c.confidence >= tau
                       else f"V1: confidence {c.confidence:.2f} < τ={tau:.2f}"),
        )
        for c in record.clues
    ]
    return aggregate_verification(
        record,
        ClueVerificationOutput(clues=clues),
        CoherenceVerificationOutput(coherent=True, primary_anomaly=None,
                                    rationale="V1: no coherence check"),
        cfg=cfg,
    )
