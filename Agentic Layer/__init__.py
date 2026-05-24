"""
Agentic Decision Layer for dermoscopic binary classification.

Two-stage system: a frozen perception backbone emits structured outputs,
and an LLM agent performs hypothesis-discriminative retrieval over a
labelled FAISS index before a deterministic aggregator produces the
final calibrated prediction with optional abstention.
"""

__version__ = "0.1.0"
