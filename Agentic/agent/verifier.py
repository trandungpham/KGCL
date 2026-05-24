"""
Stage-A -> Stage-D orchestrator.

Each stage is a single LLM call. Schema validation runs before the parsed
output is handed to the aggregator. On any failure (LLM exception, JSON
parse error, Pydantic validation error) the verifier falls back to the
V0 (no flagging) path so the dataset remains usable. The failure is
recorded in the trace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from pydantic import ValidationError

from ..perception.record import PerceptionRecord
from .aggregator import AggregatorConfig, aggregate_verification
from .schema import (
    ChaosPredictionInput, ClueVerification, ClueVerificationOutput,
    CluePredictionInput, CoherenceVerificationOutput,
    PerceptionRecordSchema, VerifiedRecord,
)
from .trace import VerificationTrace


LLMCallable = Callable[[str, str], str]
"""``(system_prompt, user_message) -> raw_string``. The verifier expects
a JSON string matching one of the typed schemas."""


_PROMPT_DIR = Path(__file__).parent / "prompts"


@dataclass
class VerifierConfig:
    stage_a_prompt_path: Path = _PROMPT_DIR / "stage_a.txt"
    stage_d_prompt_path: Path = _PROMPT_DIR / "stage_d.txt"
    aggregator: AggregatorConfig = None  # type: ignore[assignment]
    trace_dir:  Optional[Path] = None

    def __post_init__(self):
        if self.aggregator is None:
            self.aggregator = AggregatorConfig()


# ----------------------------------------------------------------------
class Verifier:
    """
    Two-stage verification pipeline.

    Build with the LLM callable for whichever stage(s) you want to use
    LLM evidence for. Stage A and Stage D can each be ``None`` — that
    stage then falls back to a "confirm everything" / "coherent"
    deterministic stub. The baselines in :mod:`Agentic.baselines` are
    instances of this class with one or both stages stubbed.
    """

    def __init__(
        self,
        llm_stage_a: Optional[LLMCallable] = None,
        llm_stage_d: Optional[LLMCallable] = None,
        cfg: Optional[VerifierConfig] = None,
    ):
        self.cfg = cfg or VerifierConfig()
        self.llm_stage_a = llm_stage_a
        self.llm_stage_d = llm_stage_d
        self._stage_a_prompt = self.cfg.stage_a_prompt_path.read_text()
        self._stage_d_prompt = self.cfg.stage_d_prompt_path.read_text()

    # ------------------------------------------------------------------
    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        trace = VerificationTrace(image_id=record.image_id)
        trace.add("input_record", _record_to_dict(record))

        input_schema = _to_input_schema(record)
        user_msg = input_schema.model_dump_json(indent=2)

        # ---- Stage A --------------------------------------------------
        stage_a_used = False
        try:
            if self.llm_stage_a is not None:
                raw_a = self.llm_stage_a(self._stage_a_prompt, user_msg)
                stage_a = _parse_stage_a(raw_a, expected_clue_names=[c.name for c in record.clues])
                stage_a_used = True
                trace.add("stage_a", {"raw": raw_a, "parsed": stage_a.model_dump()})
            else:
                stage_a = _default_stage_a(record)
                trace.add("stage_a_default", stage_a.model_dump())
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            trace.add("stage_a_error", {"error": f"{type(exc).__name__}: {exc}"})
            return self._fallback(record, trace, reason="stage_a_invalid")
        except Exception as exc:
            trace.add("stage_a_error", {"error": f"{type(exc).__name__}: {exc}"})
            return self._fallback(record, trace, reason="stage_a_exception")

        # ---- Stage D --------------------------------------------------
        stage_d_used = False
        try:
            if self.llm_stage_d is not None:
                raw_d = self.llm_stage_d(self._stage_d_prompt, user_msg)
                stage_d = _parse_stage_d(raw_d)
                stage_d_used = True
                trace.add("stage_d", {"raw": raw_d, "parsed": stage_d.model_dump()})
            else:
                stage_d = _default_stage_d(record)
                trace.add("stage_d_default", stage_d.model_dump())
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            trace.add("stage_d_error", {"error": f"{type(exc).__name__}: {exc}"})
            return self._fallback(record, trace, reason="stage_d_invalid",
                                  stage_a=stage_a, stage_a_used=stage_a_used)
        except Exception as exc:
            trace.add("stage_d_error", {"error": f"{type(exc).__name__}: {exc}"})
            return self._fallback(record, trace, reason="stage_d_exception",
                                  stage_a=stage_a, stage_a_used=stage_a_used)

        verified = aggregate_verification(
            record, stage_a, stage_d,
            cfg=self.cfg.aggregator,
            used_llm_stage_a=stage_a_used, used_llm_stage_d=stage_d_used,
        )
        trace.add("verified_record", verified.model_dump())
        self._write_trace(trace)
        return verified

    # ------------------------------------------------------------------
    def _fallback(
        self,
        record: PerceptionRecord,
        trace:  VerificationTrace,
        *,
        reason: str,
        stage_a: Optional[ClueVerificationOutput] = None,
        stage_a_used: bool = False,
    ) -> VerifiedRecord:
        stage_a = stage_a or _default_stage_a(record)
        stage_d = _default_stage_d(record)
        trace.add("fallback", {"reason": reason})
        verified = aggregate_verification(
            record, stage_a, stage_d,
            cfg=self.cfg.aggregator,
            used_llm_stage_a=stage_a_used, used_llm_stage_d=False,
            extra_meta={"fallback_reason": reason},
        )
        verified.fallback = True
        trace.add("verified_record", verified.model_dump())
        self._write_trace(trace)
        return verified

    def _write_trace(self, trace: VerificationTrace) -> None:
        if self.cfg.trace_dir is None:
            return
        path = Path(self.cfg.trace_dir) / f"{trace.image_id}.trace.json"
        trace.write_json(path)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _to_input_schema(record: PerceptionRecord) -> PerceptionRecordSchema:
    return PerceptionRecordSchema(
        image_id=record.image_id,
        diagnosis_label=record.diag_label,  # type: ignore[arg-type]
        diag_prob_benign=record.diag_prob_benign,
        diag_prob_malignant=record.diag_prob_malignant,
        clues=[
            CluePredictionInput(
                name=c.name, raw_probability=c.raw_prob, raw_confidence=c.confidence,
                threshold_applied=c.threshold, is_present=c.is_present, area_sum=c.area_sum,
            ) for c in record.clues
        ],
        chaos=[
            ChaosPredictionInput(
                name=c.name, raw_probability=c.raw_prob, raw_confidence=c.confidence,
                is_present=c.is_present,
            ) for c in record.chaos
        ],
    )


def _record_to_dict(record: PerceptionRecord) -> dict:
    d = record.to_dict()
    # Trim the embedding from the trace — it's bulky and not human-readable.
    d.pop("embedding", None)
    return d


def _parse_stage_a(raw: str, expected_clue_names) -> ClueVerificationOutput:
    if not isinstance(raw, str):
        raise ValueError("Stage A: LLM output is not a string")
    data = json.loads(raw)
    parsed = ClueVerificationOutput.model_validate(data)
    # Sanity: every emitted clue name must be one the input lists.
    expected = set(expected_clue_names)
    for c in parsed.clues:
        if c.name not in expected:
            raise ValueError(f"Stage A: unknown clue name {c.name!r}")
    return parsed


def _parse_stage_d(raw: str) -> CoherenceVerificationOutput:
    if not isinstance(raw, str):
        raise ValueError("Stage D: LLM output is not a string")
    data = json.loads(raw)
    return CoherenceVerificationOutput.model_validate(data)


# Deterministic defaults — used by stubs/baselines/fallbacks ----------
def _default_stage_a(record: PerceptionRecord) -> ClueVerificationOutput:
    return ClueVerificationOutput(clues=[
        ClueVerification(name=c.name, status="confirmed",
                         rationale="default: no Stage A verification configured")
        for c in record.clues
    ])


def _default_stage_d(record: PerceptionRecord) -> CoherenceVerificationOutput:
    return CoherenceVerificationOutput(
        coherent=True, primary_anomaly=None,
        rationale="default: no Stage D verification configured",
    )
