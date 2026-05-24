"""
V2 — rule-based Stage A only.

Encodes the pairwise compatibility prior from
``Agentic/agent/prompts/stage_a.txt`` as a hand-coded table. This is the
critical baseline that V4/V6 must beat to justify using an LLM.

Heuristic encoding:

  * If a clue fires at LOW raw_confidence (< τ_low) and the lesion has
    NO other supporting atypia signal, downgrade it.
  * Pairwise contradictions identified in the prompt's textbook
    section produce ``flagged`` status.
  * Otherwise: confirmed.

The pairwise contradictions are listed in
``_PAIRWISE_CONTRADICTIONS`` — see README §3.3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from ..agent.aggregator import AggregatorConfig, aggregate_verification
from ..agent.schema     import (
    ClueVerification, ClueVerificationOutput, CoherenceVerificationOutput,
    VerifiedRecord,
)
from ..perception.record import PerceptionRecord


# Pairs of clue names that should not co-fire at high confidence.
# Order does not matter: each pair is treated as symmetric.
_PAIRWISE_CONTRADICTIONS: List[Tuple[str, str]] = [
    ("Parallel Ridge Lines",   "Polymorphous Vessels"),
    ("White Lines",            "Thick Lines"),
]

# Clues that count as "atypia support" for the low-confidence-alone check.
_ATYPIA_CLUES: Set[str] = {
    "Grey Blue Structures",
    "Polymorphous Vessels",
    "Thick Lines",
    "Black Dots & Clods",
    "Radial Lines / Pseudopods",
    "Angulated Lines",
    "White Lines",
}


@dataclass
class V2RuleStageA:
    tau_low_confidence: float = 0.50
    high_confidence:    float = 0.70
    cfg: Optional[AggregatorConfig] = None

    def verify(self, record: PerceptionRecord) -> VerifiedRecord:
        return v2_rule_stage_a(
            record,
            tau_low=self.tau_low_confidence,
            high_conf=self.high_confidence,
            cfg=self.cfg,
        )


def v2_rule_stage_a(
    record: PerceptionRecord,
    *,
    tau_low:    float = 0.50,
    high_conf:  float = 0.70,
    cfg:        Optional[AggregatorConfig] = None,
) -> VerifiedRecord:
    fired = {c.name for c in record.fired_clues()}
    high_conf_fired = {c.name for c in record.high_confidence_fired_clues(floor=high_conf)}

    # Detect any active contradictions once per record.
    active_pairs: List[Tuple[str, str]] = []
    for a, b in _PAIRWISE_CONTRADICTIONS:
        if a in high_conf_fired and b in high_conf_fired:
            active_pairs.append((a, b))
    in_contradiction: Set[str] = {x for pair in active_pairs for x in pair}

    other_atypia_present = bool(_ATYPIA_CLUES & fired)

    clues: List[ClueVerification] = []
    for c in record.clues:
        if not c.is_present:
            clues.append(ClueVerification(
                name=c.name, status="confirmed",
                rationale="V2: clue absent — nothing to verify",
            ))
            continue

        if c.name in in_contradiction:
            partners = [b if a == c.name else a for a, b in active_pairs if c.name in (a, b)]
            clues.append(ClueVerification(
                name=c.name, status="flagged",
                rationale=f"V2: contradicts co-firing high-confidence clue(s): {', '.join(partners)}",
            ))
            continue

        if c.confidence < tau_low and (c.name not in _ATYPIA_CLUES or not other_atypia_present):
            clues.append(ClueVerification(
                name=c.name, status="downgraded",
                rationale=f"V2: low raw_confidence {c.confidence:.2f} and no other atypia signal",
            ))
            continue

        clues.append(ClueVerification(
            name=c.name, status="confirmed",
            rationale="V2: consistent with co-firings and pairwise prior",
        ))

    return aggregate_verification(
        record,
        ClueVerificationOutput(clues=clues),
        CoherenceVerificationOutput(coherent=True, primary_anomaly=None,
                                    rationale="V2: no coherence check"),
        cfg=cfg,
    )
