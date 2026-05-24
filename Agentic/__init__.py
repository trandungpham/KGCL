"""
LLM Verification Layer for Dermoscopic Chaos & Clues.

A post-hoc auditor over a frozen perception model. The agent reads the
model's structured outputs and emits a *verified perception record*: each
clue prediction tagged ``confirmed`` / ``flagged`` / ``downgraded`` with a
structured rationale. The agent never modifies the underlying diagnosis or
clue/chaos logits.
"""

__version__ = "0.1.0"
