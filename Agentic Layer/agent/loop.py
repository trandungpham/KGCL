"""
Fixed-budget agentic decision loop.

Public surface
--------------
* :class:`AgentLoop` — instantiate with a :class:`Retriever`, an
  ``LLMCallable`` (string -> string -> string returning JSON), an
  :class:`AggregatorConfig`, and an :class:`AbstainConfig`.
* ``loop.run(record)`` -> :class:`AgentDecision`.

Termination contract
--------------------
The loop always terminates within ``max_iterations`` (default 3). It
falls back to ``sign(P_A)`` with ``abstain=True`` on:

* Pydantic schema validation failures.
* Retriever / aggregator exceptions.
* LLM exceptions (TimeoutError, etc.) — re-raised only if it's not a
  recoverable string-formatting issue.

The fallback path is *the* primary safety contract — every error funnels
through it and produces a structured trace entry.
"""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from pydantic import TypeAdapter, ValidationError

from .aggregator import AggregatorConfig, aggregate
from .abstain    import AbstainConfig, abstain_check
from .prompt     import render_system_prompt, render_user_turn
from .schema     import (
    AgentAction,
    AgentDecision,
    EvidenceAssessment,
    HypothesisFormation,
    RetrievalQueryCall,
    Stop,
)
from .trace import Trace


# A callable: (system_prompt, user_message) -> raw JSON string from the LLM.
LLMCallable = Callable[[str, str], str]

_ACTION_ADAPTER = TypeAdapter(AgentAction)


@dataclass
class LoopConfig:
    max_iterations:    int  = 3
    max_refute_probes: int  = 1
    label_entropy_stop_threshold: float = 0.1
    trace_dir: Optional[Path] = None


# ----------------------------------------------------------------------
class AgentLoop:
    def __init__(
        self,
        retriever,
        llm: LLMCallable,
        aggregator_config: Optional[AggregatorConfig] = None,
        abstain_config:    Optional[AbstainConfig] = None,
        loop_config:       Optional[LoopConfig] = None,
        clue_names:  Optional[Sequence[str]] = None,
        chaos_names: Optional[Sequence[str]] = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.cfg_agg     = aggregator_config or AggregatorConfig()
        self.cfg_abstain = abstain_config    or AbstainConfig()
        self.cfg_loop    = loop_config       or LoopConfig()
        self.clue_names  = list(clue_names  or retriever.clue_names)
        self.chaos_names = list(chaos_names or retriever.chaos_names)

    # ------------------------------------------------------------------
    def run(self, record) -> AgentDecision:
        trace = Trace(image_id=record.image_id)
        try:
            return self._run(record, trace)
        except Exception as exc:
            trace.add(iteration=-1, kind="error", payload={
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            })
            return self._fallback_decision(record, trace, reason="exception")
        finally:
            self._write_trace(trace)

    # ------------------------------------------------------------------
    def _run(self, record, trace: Trace) -> AgentDecision:
        system_prompt = render_system_prompt(
            clue_names=self.clue_names,
            chaos_names=self.chaos_names,
            max_iterations=self.cfg_loop.max_iterations,
        )

        history: List[Dict] = []
        hypothesis_set = False
        last_retrieval_summary: Optional[Dict] = None
        retrieved_cases: list = []
        refute_probes_used = 0
        stop_reason = "iteration_cap"

        for iteration in range(1, self.cfg_loop.max_iterations + 1):
            user_msg = render_user_turn(
                perception_record_dict=record.to_dict(),
                iteration=iteration,
                last_retrieval_summary=last_retrieval_summary,
            )
            try:
                raw = self.llm(system_prompt, user_msg)
                action = self._parse_action(raw)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                trace.add(iteration=iteration, kind="error", payload={
                    "type": "schema_violation",
                    "message": str(exc),
                })
                return self._fallback_decision(record, trace, reason="schema_violation")

            trace.add(iteration=iteration, kind=action.type, payload=action.model_dump())
            history.append({"iteration": iteration, "action": action.model_dump()})

            if isinstance(action, HypothesisFormation):
                if hypothesis_set:
                    return self._fallback_decision(record, trace, reason="double_hypothesis")
                hypothesis_set = True
                continue

            if isinstance(action, RetrievalQueryCall):
                if action.intent == "refute":
                    if refute_probes_used >= self.cfg_loop.max_refute_probes:
                        return self._fallback_decision(record, trace, reason="refute_cap")
                    refute_probes_used += 1
                try:
                    from ..retrieval.retrieve import RetrievalQuery
                    query = RetrievalQuery(
                        k=action.k,
                        mode=action.mode,
                        intent=action.intent,
                        clue_constraints=action.clue_constraints,
                        chaos_constraints=action.chaos_constraints,
                    )
                    retrieved_cases = self.retriever.search(record.embedding, query)
                except Exception as exc:
                    trace.add(iteration=iteration, kind="error", payload={
                        "type": "retriever_error",
                        "message": str(exc),
                    })
                    return self._fallback_decision(record, trace, reason="retriever_error")

                last_retrieval_summary = _summarise_retrieval(retrieved_cases)
                trace.add(iteration=iteration, kind="retrieval_result",
                          payload=last_retrieval_summary)

                if last_retrieval_summary["label_entropy"] <= self.cfg_loop.label_entropy_stop_threshold:
                    stop_reason = "label_convergence"
                    break
                continue

            if isinstance(action, EvidenceAssessment):
                if action.sufficient:
                    stop_reason = "sufficient_evidence"
                    break
                continue

            if isinstance(action, Stop):
                stop_reason = action.reason
                break

        agg_result = aggregate(record, retrieved_cases, self.cfg_agg)
        trace.add(iteration=iteration, kind="aggregate", payload=_aggregate_payload(agg_result))

        abstain_decision = abstain_check(agg_result, record, self.cfg_abstain)
        trace.add(iteration=iteration, kind="abstain", payload={
            "abstain": abstain_decision.abstain,
            "reasons": abstain_decision.reasons,
            "score_margin": abstain_decision.score_margin,
            "joint_min_confidence": abstain_decision.joint_min_confidence,
            "retrieval_entropy": abstain_decision.retrieval_entropy,
            "stop_reason": stop_reason,
        })

        label = "malignant" if agg_result.score_malignant >= 0.5 else "benign"
        return AgentDecision(
            image_id=record.image_id,
            label=label,
            score=float(agg_result.score_malignant),
            abstain=abstain_decision.abstain,
            abstain_reasons=abstain_decision.reasons,
            iterations=iteration,
            fallback=False,
            trace_path=str(self._trace_path(record)) if self.cfg_loop.trace_dir else None,
        )

    # ------------------------------------------------------------------
    def _parse_action(self, raw: str) -> AgentAction:
        if not isinstance(raw, str):
            raise ValueError("LLM output must be a JSON string")
        data = json.loads(raw)
        return _ACTION_ADAPTER.validate_python(data)

    def _fallback_decision(self, record, trace: Trace, reason: str) -> AgentDecision:
        p_a = float(record.diag_probs[1])
        label = "malignant" if p_a >= 0.5 else "benign"
        trace.add(iteration=-1, kind="fallback", payload={
            "reason": reason,
            "score_used": p_a,
            "label": label,
        })
        return AgentDecision(
            image_id=record.image_id,
            label=label,
            score=p_a,
            abstain=True,
            abstain_reasons=[f"fallback:{reason}"],
            iterations=0,
            fallback=True,
            trace_path=str(self._trace_path(record)) if self.cfg_loop.trace_dir else None,
        )

    def _trace_path(self, record) -> Optional[Path]:
        if self.cfg_loop.trace_dir is None:
            return None
        return Path(self.cfg_loop.trace_dir) / f"{record.image_id}.trace.json"

    def _write_trace(self, trace: Trace) -> None:
        if self.cfg_loop.trace_dir is None:
            return
        path = Path(self.cfg_loop.trace_dir) / f"{trace.image_id}.trace.json"
        trace.write_json(path)


# ----------------------------------------------------------------------
def _summarise_retrieval(cases) -> Dict:
    n = len(cases)
    if n == 0:
        return {"n": 0, "labels": {"benign": 0, "malignant": 0}, "label_entropy": 1.0,
                "mean_similarity": 0.0, "top_case_id": None}
    n_mal = sum(1 for c in cases if c.label_idx == 1)
    n_ben = n - n_mal
    share_mal = n_mal / n
    share_ben = n_ben / n
    import math
    entropy = (
        0.0 if share_mal in (0.0, 1.0)
        else -(share_mal * math.log2(share_mal) + share_ben * math.log2(share_ben))
    )
    return {
        "n": n,
        "labels": {"benign": n_ben, "malignant": n_mal},
        "label_entropy": float(entropy),
        "mean_similarity": float(sum(c.similarity for c in cases) / n),
        "top_case_id": cases[0].case_id,
    }


def _aggregate_payload(result) -> Dict:
    return {
        "score_malignant":   result.score_malignant,
        "score_benign":      result.score_benign,
        "perception_score":  result.perception_score,
        "retrieval_score":   result.retrieval_score,
        "prior":             result.prior,
        "alpha":             result.alpha,
        "retrieval_entropy": result.retrieval_entropy,
        "retrieved_count":   result.retrieved_count,
    }
