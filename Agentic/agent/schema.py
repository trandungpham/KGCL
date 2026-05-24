"""
Pydantic schemas for the verification agent.

Every LLM response must validate against one of these schemas before
becoming part of the verified record. Schema-validation failure forces
the case to the V0 (no-flagging) fallback so the dataset remains usable
even on degenerate LLM outputs.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ----------------------------------------------------------------------
# Input view — what the LLM sees of the perception record.
# Patient demographics are excluded by construction.
# ----------------------------------------------------------------------
class CluePredictionInput(BaseModel):
    name:               str
    raw_probability:    float = Field(ge=0.0, le=1.0)
    raw_confidence:     float = Field(ge=0.0, le=1.0)
    threshold_applied:  float = Field(ge=0.0, le=1.0)
    is_present:         bool
    area_sum:           float = Field(ge=0.0, le=1.0)


class ChaosPredictionInput(BaseModel):
    name:               str
    raw_probability:    float = Field(ge=0.0, le=1.0)
    raw_confidence:     float = Field(ge=0.0, le=1.0)
    is_present:         bool


class PerceptionRecordSchema(BaseModel):
    image_id: str

    diagnosis_label:    Literal["benign", "malignant"]
    diag_prob_benign:    float = Field(ge=0.0, le=1.0)
    diag_prob_malignant: float = Field(ge=0.0, le=1.0)

    clues:  List[CluePredictionInput]
    chaos:  List[ChaosPredictionInput]


# ----------------------------------------------------------------------
# Stage A — per-clue verification output (from LLM or rule baseline).
# ----------------------------------------------------------------------
ClueStatus = Literal["confirmed", "flagged", "downgraded"]


class ClueVerification(BaseModel):
    name:       str
    status:     ClueStatus
    rationale:  str = Field(max_length=400)


class ClueVerificationOutput(BaseModel):
    """Stage A LLM output: per-clue status + rationale for every clue."""
    clues: List[ClueVerification]

    @field_validator("clues")
    @classmethod
    def _no_demographic_terms(cls, v: List[ClueVerification]) -> List[ClueVerification]:
        forbidden = {"age", "sex", "site", "skin type", "fitzpatrick", "ethnicity", "patient"}
        for c in v:
            low = c.rationale.lower()
            for tok in forbidden:
                if tok in low:
                    raise ValueError(
                        f"rationale for {c.name!r} mentions forbidden demographic term {tok!r}"
                    )
        return v


# ----------------------------------------------------------------------
# Stage D — algorithm coherence output.
# ----------------------------------------------------------------------
class CoherenceVerificationOutput(BaseModel):
    coherent:        bool
    primary_anomaly: Optional[str] = Field(default=None, max_length=240)
    rationale:       str           = Field(max_length=400)

    @field_validator("rationale")
    @classmethod
    def _no_demographic_terms(cls, v: str) -> str:
        forbidden = {"age", "sex", "anatomic site", "skin type", "fitzpatrick", "ethnicity"}
        low = v.lower()
        for tok in forbidden:
            if tok in low:
                raise ValueError(f"rationale mentions forbidden demographic term {tok!r}")
        return v


# ----------------------------------------------------------------------
# Final verified record — what the deterministic aggregator emits.
# ----------------------------------------------------------------------
class VerifiedClue(BaseModel):
    name:                str
    is_present:          bool
    raw_probability:     float
    raw_confidence:      float
    threshold_applied:   float
    status:              ClueStatus
    adjusted_confidence: float = Field(ge=0.0, le=1.0)
    rationale:           str


class VerifiedRecord(BaseModel):
    image_id: str

    diagnosis_label:    Literal["benign", "malignant"]
    diag_prob_benign:    float
    diag_prob_malignant: float

    clues: List[VerifiedClue]
    chaos: List[ChaosPredictionInput]

    coherent:        bool
    primary_anomaly: Optional[str] = None
    coherence_rationale: str       = ""

    case_abstain: bool
    abstain_reasons: List[str] = Field(default_factory=list)

    # Provenance — useful for traces, never read by other components.
    used_llm_stage_a: bool = False
    used_llm_stage_d: bool = False
    fallback:         bool = False
    meta: Dict[str, object] = Field(default_factory=dict)
