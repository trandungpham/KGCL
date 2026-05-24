"""Verification agent: schema, prompts, orchestrator, aggregator, trace."""

from .schema     import (
    CluePredictionInput, ChaosPredictionInput, PerceptionRecordSchema,
    ClueVerificationOutput, CoherenceVerificationOutput, VerifiedRecord,
    VerifiedClue, ClueStatus,
)
from .aggregator import (
    AggregatorConfig, aggregate_verification, AbstainPolicy,
)
from .verifier   import (
    Verifier, VerifierConfig, LLMCallable,
)
from .trace      import VerificationTrace

__all__ = [
    "CluePredictionInput", "ChaosPredictionInput", "PerceptionRecordSchema",
    "ClueVerificationOutput", "CoherenceVerificationOutput", "VerifiedRecord",
    "VerifiedClue", "ClueStatus",
    "AggregatorConfig", "aggregate_verification", "AbstainPolicy",
    "Verifier", "VerifierConfig", "LLMCallable",
    "VerificationTrace",
]
