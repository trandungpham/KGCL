"""
V7 — V6 plus a deterministic retrieval sanity check.

For each clue that survived V6 as ``confirmed``, retrieve the k nearest
neighbours from the C&C corpus that share that clue's annotation. If the
input embedding's mean similarity to those neighbours is *below* a tuned
threshold (i.e. the input is far from the centroid of clue-positive
neighbours), downgrade the clue's status from ``confirmed`` to ``flagged``.

This step uses no LLM — it is a purely deterministic post-processing
overlay on top of V6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..agent.verifier  import VerifierConfig, LLMCallable
from ..agent.schema    import VerifiedRecord, VerifiedClue
from ..agent.aggregator import AggregatorConfig
from ..perception.record import PerceptionRecord
from ..retrieval.retrieve import Retriever, RetrievalQuery
from .v6_llm_full import v6_llm_full


def _factor_for(status: str, cfg: AggregatorConfig) -> float:
    if status == "confirmed":  return cfg.factor_confirmed
    if status == "flagged":    return cfg.factor_flagged
    return cfg.factor_downgraded


@dataclass
class V7LLMFullPlusRetrieval:
    llm_stage_a:  LLMCallable
    llm_stage_d:  LLMCallable
    retriever:    Retriever
    k:            int   = 5
    sim_floor:    float = 0.50      # mean cosine sim below this -> flag
    cfg:          Optional[VerifierConfig] = None

    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        return v7_llm_full_plus_retrieval(
            record,
            llm_stage_a=self.llm_stage_a, llm_stage_d=self.llm_stage_d,
            retriever=self.retriever, k=self.k, sim_floor=self.sim_floor, cfg=self.cfg,
        )


def v7_llm_full_plus_retrieval(
    record: PerceptionRecord, *,
    llm_stage_a:  LLMCallable,
    llm_stage_d:  LLMCallable,
    retriever:    Retriever,
    k:            int   = 5,
    sim_floor:    float = 0.50,
    cfg:          Optional[VerifierConfig] = None,
) -> VerifiedRecord:
    verified = v6_llm_full(record, llm_stage_a=llm_stage_a, llm_stage_d=llm_stage_d, cfg=cfg)

    agg_cfg = (cfg.aggregator if cfg is not None else AggregatorConfig())
    new_clues: list[VerifiedClue] = []
    for vc in verified.clues:
        if vc.status != "confirmed" or not vc.is_present:
            new_clues.append(vc)
            continue
        # Pull k neighbours that share THIS clue's annotation; if mean sim
        # is below the floor, the input is far from the clue-positive
        # cluster -> the clue's firing is unsupported by the corpus.
        cases = retriever.search(
            embedding=record.embedding,
            query=RetrievalQuery(k=k, require_clue=vc.name),
        )
        if len(cases) < k:
            # Not enough neighbours to make a confident call — leave as-is.
            new_clues.append(vc); continue
        mean_sim = float(np.mean([c.similarity for c in cases]))
        if mean_sim < sim_floor:
            new_clues.append(VerifiedClue(
                name=vc.name, is_present=vc.is_present,
                raw_probability=vc.raw_probability, raw_confidence=vc.raw_confidence,
                threshold_applied=vc.threshold_applied,
                status="flagged",
                adjusted_confidence=vc.raw_confidence * _factor_for("flagged", agg_cfg),
                rationale=(vc.rationale + f"  || V7 retrieval: mean_sim={mean_sim:.2f} "
                           f"to k={k} {vc.name}-positive neighbours < floor={sim_floor:.2f}"),
            ))
        else:
            new_clues.append(vc)

    verified.clues = new_clues
    # Recompute case-level abstain (the new flags may push us over the threshold).
    n_flagged = sum(1 for c in new_clues if c.status == "flagged")
    if n_flagged >= agg_cfg.flagged_threshold and not verified.case_abstain:
        verified.case_abstain = True
        verified.abstain_reasons.append(f"n_flagged={n_flagged}>={agg_cfg.flagged_threshold}")
    return verified
