"""V6 — full agent (Stage A + Stage D both LLM-driven). The proposed system."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..agent.verifier import Verifier, VerifierConfig, LLMCallable
from ..agent.schema   import VerifiedRecord
from ..perception.record import PerceptionRecord


@dataclass
class V6LLMFull:
    llm_stage_a: LLMCallable
    llm_stage_d: LLMCallable
    cfg: Optional[VerifierConfig] = None

    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        return v6_llm_full(record, llm_stage_a=self.llm_stage_a,
                           llm_stage_d=self.llm_stage_d, cfg=self.cfg)


def v6_llm_full(
    record: PerceptionRecord, *,
    llm_stage_a: LLMCallable,
    llm_stage_d: LLMCallable,
    cfg: Optional[VerifierConfig] = None,
) -> VerifiedRecord:
    return Verifier(llm_stage_a=llm_stage_a, llm_stage_d=llm_stage_d, cfg=cfg).verify(record)
