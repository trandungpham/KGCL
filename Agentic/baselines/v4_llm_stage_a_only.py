"""V4 — LLM Stage A only; deterministic Stage D = coherent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..agent.verifier import Verifier, VerifierConfig, LLMCallable
from ..agent.schema   import VerifiedRecord
from ..perception.record import PerceptionRecord


@dataclass
class V4LLMStageA:
    llm:  LLMCallable
    cfg:  Optional[VerifierConfig] = None

    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        return v4_llm_stage_a(record, llm=self.llm, cfg=self.cfg)


def v4_llm_stage_a(
    record: PerceptionRecord, *, llm: LLMCallable,
    cfg: Optional[VerifierConfig] = None,
) -> VerifiedRecord:
    return Verifier(llm_stage_a=llm, llm_stage_d=None, cfg=cfg).verify(record)
