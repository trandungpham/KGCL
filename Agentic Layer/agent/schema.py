"""
Typed Pydantic models for LLM tool I/O.

The LLM must emit JSON matching exactly one of these schemas at every
step. Anything else triggers the fallback path (``sign(P_A)`` with
``abstain=True``) — the agent never sees free-form text.

The schemas are intentionally narrow:

* ``HypothesisFormation`` is fired exactly once at the start.
* ``RetrievalQueryCall`` is fired up to ``max_iterations - 1`` times.
* ``EvidenceAssessment`` follows every retrieval; ``Stop`` terminates the loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


HypothesisName = Literal["benign", "malignant"]
QueryIntent    = Literal["support", "refute", "explore"]
RetrievalMode  = Literal["pure", "filter", "rerank"]


class HypothesisFormation(BaseModel):
    """Step 2 — pick a leading hypothesis from a fixed two-element set."""
    type: Literal["hypothesis_formation"] = "hypothesis_formation"
    leading: HypothesisName
    confidence_note: Optional[str] = Field(
        default=None, max_length=240,
        description="Optional free-text rationale; only logged, never reaches tools.",
    )


class RetrievalQueryCall(BaseModel):
    """Step 3 / 5 — request a typed retrieval."""
    type: Literal["retrieval_query"] = "retrieval_query"
    k: int = Field(ge=1, le=50)
    mode: RetrievalMode = "pure"
    intent: QueryIntent = "support"
    clue_constraints:  Dict[str, bool] = Field(default_factory=dict)
    chaos_constraints: Dict[str, bool] = Field(default_factory=dict)

    @field_validator("clue_constraints", "chaos_constraints")
    @classmethod
    def _no_demographics(cls, v: Dict[str, bool]):
        forbidden = {"age", "sex", "site", "anatomy", "anatomic_site",
                     "skin_type", "fitzpatrick", "ethnicity"}
        bad = [k for k in v if k.lower() in forbidden]
        if bad:
            raise ValueError(f"forbidden constraint keys: {bad}")
        return v


class EvidenceAssessment(BaseModel):
    """Step 4 — inspect the latest retrieval and decide what to do next."""
    type: Literal["evidence_assessment"] = "evidence_assessment"
    sufficient: bool
    rationale_summary: Optional[str] = Field(default=None, max_length=240)


class Stop(BaseModel):
    """Step 6 — declare the loop finished. The aggregator then runs."""
    type: Literal["stop"] = "stop"
    reason: Literal["sufficient_evidence", "iteration_cap", "label_convergence"]


AgentAction = Union[HypothesisFormation, RetrievalQueryCall, EvidenceAssessment, Stop]


# ----------------------------------------------------------------------
# Aggregator return type — re-exported for trace and downstream code.
# ----------------------------------------------------------------------
@dataclass
class AggregateResult:
    score_malignant: float
    score_benign:    float
    perception_score: float
    retrieval_score:  float
    prior:            float
    alpha:            float
    retrieval_entropy: float
    retrieved_count:  int


@dataclass
class AgentDecision:
    """Final agent output — never contains free-form clinical text."""
    image_id: str
    label:    Literal["benign", "malignant"]
    score:    float                     # P(malignant)
    abstain:  bool
    abstain_reasons: List[str]
    iterations: int
    fallback:  bool
    trace_path: Optional[str] = None
