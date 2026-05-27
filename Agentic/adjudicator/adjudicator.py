"""
Adjudicator orchestrator (README §3.5).

One LLM call per disagreeing concept (NOT per image). Inputs are the
full :class:`AdjudicationInput`; output is an :class:`AdjudicationDecision`
that names the chosen probability, confidence, and provenance.

On any failure (LLM exception, JSON parse error, Pydantic validation,
forbidden term in the rationale) the adjudicator falls back to the
deterministic rule from README §3.5: trust the higher-confidence
opinion. The failure is captured in the trace.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from .llm_client import StrictJSONLLMClient
from .schema     import (
    AdjudicationDecision, AdjudicationInput, AdjudicationOutput, ConceptOpinion,
)
from .trace      import AdjudicationTrace


_PROMPT_PATH = Path(__file__).parent / "prompts" / "adjudicate.txt"


@dataclass
class AdjudicatorConfig:
    prompt_path:  Path = _PROMPT_PATH
    trace_dir:    Optional[Path] = None
    llm_model:    Optional[str] = None    # provenance only


# ----------------------------------------------------------------------
class Adjudicator:
    def __init__(self, client: StrictJSONLLMClient, cfg: Optional[AdjudicatorConfig] = None):
        self.client = client
        self.cfg = cfg or AdjudicatorConfig()
        self._prompt = self.cfg.prompt_path.read_text()
        self._prompt_sha = hashlib.sha256(self._prompt.encode()).hexdigest()[:12]

    # ------------------------------------------------------------------
    def adjudicate(self, payload: AdjudicationInput) -> AdjudicationDecision:
        """Single concept; the disputed concept is the one with
        ``is_under_adjudication=True`` inside payload.all_concepts."""
        trace = AdjudicationTrace(
            image_id=payload.image_id,
            concept_name=payload.concept_under_adjudication,
        )
        trace.add("input", payload.model_dump())

        target = next(c for c in payload.all_concepts if c.is_under_adjudication)
        try:
            user_msg = payload.model_dump_json(indent=2)
            output: AdjudicationOutput = self.client.call(self._prompt, user_msg)
            trace.add("llm_output", output.model_dump())
            decision = self._apply_choice(target, output, fallback=False)
        except Exception as exc:
            trace.add("error", {"type": type(exc).__name__, "message": str(exc)})
            decision = self._fallback(target)
            trace.add("fallback", decision.model_dump())

        decision.llm_model  = self.cfg.llm_model
        decision.prompt_sha = self._prompt_sha
        trace.add("decision", decision.model_dump())
        self._write_trace(trace)
        return decision

    def adjudicate_many(self, payloads: Sequence[AdjudicationInput]) -> List[AdjudicationDecision]:
        return [self.adjudicate(p) for p in payloads]

    # ------------------------------------------------------------------
    @staticmethod
    def _apply_choice(target: ConceptOpinion, output: AdjudicationOutput,
                      *, fallback: bool) -> AdjudicationDecision:
        if output.choice == "multi":
            prob, conf = target.p_multi, target.conf_multi
        elif output.choice == "spec":
            prob, conf = target.p_spec, target.conf_spec
        else:  # abstain
            # Use the midpoint and floor confidence to keep downstream
            # numerics well-defined; the downstream consumer knows this
            # cell is abstained from the trace.
            prob, conf = 0.5 * (target.p_multi + target.p_spec), 0.0
        return AdjudicationDecision(
            concept_name=target.name, choice=output.choice,
            applied_prob=float(prob), applied_conf=float(conf),
            rationale=output.rationale, fallback=fallback,
        )

    @staticmethod
    def _fallback(target: ConceptOpinion) -> AdjudicationDecision:
        """Deterministic safety net: trust higher-confidence opinion."""
        if target.conf_multi >= target.conf_spec:
            choice, prob, conf = "multi", target.p_multi, target.conf_multi
        else:
            choice, prob, conf = "spec", target.p_spec, target.conf_spec
        return AdjudicationDecision(
            concept_name=target.name, choice=choice,
            applied_prob=float(prob), applied_conf=float(conf),
            rationale=(f"fallback: trust-higher-confidence "
                       f"(conf_multi={target.conf_multi:.2f}, "
                       f"conf_spec={target.conf_spec:.2f})"),
            fallback=True,
        )

    def _write_trace(self, trace: AdjudicationTrace) -> None:
        if self.cfg.trace_dir is None:
            return
        path = Path(self.cfg.trace_dir) / f"{trace.image_id}__{_safe(trace.concept_name)}.trace.json"
        trace.write_json(path)


def _safe(s: str) -> str:
    return s.lower().replace(" ", "_").replace("/", "_")
