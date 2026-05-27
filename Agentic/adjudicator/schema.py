"""
Pydantic schemas for the disagreement-gated adjudicator.

Strictness contract:

* The LLM emits **one** :class:`AdjudicationOutput` per disagreeing
  concept.
* It cannot emit a probability, modify other concepts, recommend a
  diagnosis, or refer to patient metadata.
* Schema-violation -> the deterministic fallback (trust the
  higher-confidence opinion) per README §3.5.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ----------------------------------------------------------------------
class ConceptOpinion(BaseModel):
    """A single concept's two opinions, as the LLM sees them."""
    name:        str
    kind:        Literal["clue", "chaos"]
    p_multi:     float = Field(ge=0.0, le=1.0)
    conf_multi:  float = Field(ge=0.0, le=1.0)
    p_spec:      float = Field(ge=0.0, le=1.0)
    conf_spec:   float = Field(ge=0.0, le=1.0)
    disagreement: float = Field(ge=0.0, le=1.0)
    is_under_adjudication: bool


# ----------------------------------------------------------------------
class AdjudicationInput(BaseModel):
    """The bundle handed to the LLM for one adjudication call."""
    image_id:               str
    diagnosis_label:        Literal["benign", "malignant"]
    diagnosis_probability:  float = Field(ge=0.0, le=1.0)
    concept_under_adjudication: str
    all_concepts:           List[ConceptOpinion]

    @field_validator("all_concepts")
    @classmethod
    def _exactly_one_under_adjudication(cls, v: List[ConceptOpinion]) -> List[ConceptOpinion]:
        n = sum(1 for c in v if c.is_under_adjudication)
        if n != 1:
            raise ValueError(f"exactly one concept must be is_under_adjudication=True; got {n}")
        return v


# ----------------------------------------------------------------------
class AdjudicationOutput(BaseModel):
    """The only shape the LLM is allowed to emit."""
    choice:    Literal["multi", "spec", "abstain"]
    rationale: str = Field(max_length=240,
                           description="≤240 chars, cites which other concepts support the choice")

    @field_validator("rationale")
    @classmethod
    def _no_demographics_or_numbers(cls, v: str) -> str:
        forbidden = {
            "age", "sex", "anatomic site", "anatomy", "skin type",
            "fitzpatrick", "ethnicity", "patient",
        }
        low = v.lower()
        for tok in forbidden:
            if tok in low:
                raise ValueError(f"rationale mentions forbidden demographic term {tok!r}")
        # Forbid numeric probability mentions ("0.42", "42%") — the LLM
        # may not emit a probability.
        import re
        if re.search(r"\b\d+(\.\d+)?%", v) or re.search(r"\b0\.\d+\b", v):
            raise ValueError("rationale contains a numeric probability — forbidden")
        return v


# ----------------------------------------------------------------------
class AdjudicationDecision(BaseModel):
    """Carry the LLM choice + applied probability + provenance."""
    concept_name:  str
    choice:        Literal["multi", "spec", "abstain"]
    applied_prob:  float = Field(ge=0.0, le=1.0)
    applied_conf:  float = Field(ge=0.0, le=1.0)
    rationale:     str
    fallback:      bool = False
    llm_model:     Optional[str] = None
    prompt_sha:    Optional[str] = None
