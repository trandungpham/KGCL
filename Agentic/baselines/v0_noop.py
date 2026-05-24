"""V0 — no verification. Returns the perception record unmodified."""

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
class V0NoOp:
    cfg: Optional[AggregatorConfig] = None

    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        return v0_noop(record, cfg=self.cfg)


def v0_noop(record: PerceptionRecord, cfg: Optional[AggregatorConfig] = None) -> VerifiedRecord:
    stage_a = ClueVerificationOutput(clues=[
        ClueVerification(name=c.name, status="confirmed", rationale="V0: no verification")
        for c in record.clues
    ])
    stage_d = CoherenceVerificationOutput(
        coherent=True, primary_anomaly=None, rationale="V0: no coherence check",
    )
    return aggregate_verification(record, stage_a, stage_d, cfg=cfg)
