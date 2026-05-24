"""V5 — LLM Stage D only; Stage A defaults to confirmed-all."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..agent.verifier import Verifier, VerifierConfig, LLMCallable
from ..agent.schema   import VerifiedRecord
from ..perception.record import PerceptionRecord


@dataclass
class V5LLMStageD:
    llm:  LLMCallable
    cfg:  Optional[VerifierConfig] = None

    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        return v5_llm_stage_d(record, llm=self.llm, cfg=self.cfg)


def v5_llm_stage_d(
    record: PerceptionRecord, *, llm: LLMCallable,
    cfg: Optional[VerifierConfig] = None,
) -> VerifiedRecord:
    return Verifier(llm_stage_a=None, llm_stage_d=llm, cfg=cfg).verify(record)
