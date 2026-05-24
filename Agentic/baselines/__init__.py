"""
Verification baselines V0-V7.

Every baseline produces the same :class:`VerifiedRecord` schema as the
full agent so they can be evaluated side-by-side. The contract is:

  verify(record: PerceptionRecord, **kwargs) -> VerifiedRecord

V0   no flagging (raw perception)
V1   confidence threshold flagging  (no LLM)
V2   rule-based Stage A only         (no LLM)
V3   rule-based A + D                (no LLM — the bar for the LLM)
V4   LLM Stage A only
V5   LLM Stage D only
V6   LLM Stage A + D                 (the proposed system)
V7   V6 + deterministic retrieval sanity check
"""

from .v0_noop                  import V0NoOp,              v0_noop
from .v1_confidence_threshold  import V1ConfidenceThreshold, v1_confidence_threshold
from .v2_rule_stage_a          import V2RuleStageA,        v2_rule_stage_a
from .v3_rule_stage_a_and_d    import V3RuleStageAandD,    v3_rule_stage_a_and_d
from .v4_llm_stage_a_only      import V4LLMStageA,         v4_llm_stage_a
from .v5_llm_stage_d_only      import V5LLMStageD,         v5_llm_stage_d
from .v6_llm_full              import V6LLMFull,           v6_llm_full
from .v7_llm_full_plus_retrieval import V7LLMFullPlusRetrieval, v7_llm_full_plus_retrieval

__all__ = [
    "V0NoOp",                  "v0_noop",
    "V1ConfidenceThreshold",   "v1_confidence_threshold",
    "V2RuleStageA",            "v2_rule_stage_a",
    "V3RuleStageAandD",        "v3_rule_stage_a_and_d",
    "V4LLMStageA",             "v4_llm_stage_a",
    "V5LLMStageD",             "v5_llm_stage_d",
    "V6LLMFull",               "v6_llm_full",
    "V7LLMFullPlusRetrieval",  "v7_llm_full_plus_retrieval",
]
