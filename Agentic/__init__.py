"""
Disagreement-Gated LLM Adjudication for Dermoscopic Chaos & Clues.

Two learned opinions per concept (multi-task perception model +
single-concept binary specialist), compared via a per-concept
disagreement gate. Agree-cases run through a deterministic weighted
ensemble; disagree-cases trigger an LLM adjudicator that picks which
opinion to trust, with a structured rationale.
"""

__version__ = "0.2.0"
