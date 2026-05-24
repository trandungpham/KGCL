"""
Deterministic retrieval tool consumed by the agent loop.

The agent submits a typed :class:`RetrievalQuery` and gets back a list of
:class:`RetrievedCase` objects. The LLM never touches FAISS directly — the
``Retriever`` validates the filters against the index sidecar before any
similarity search runs.

Two retrieval modes:

* **pure**       — top-k nearest neighbours by inner-product similarity.
* **conditional** — same neighbour search, then either filter or rerank
  by clue / chaos presence constraints (``filter`` returns at most ``k``
  cases that satisfy *all* constraints; ``rerank`` returns ``k`` cases
  ordered by similarity but with a soft score that down-weights mismatches).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd

from .build_index import (
    DEFAULT_INDEX_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SIDECAR_PATH,
)


MAX_K = 50  # hard cap from README section 3.3


# ----------------------------------------------------------------------
@dataclass
class RetrievalQuery:
    """Typed retrieval call. All fields are validated by Retriever.search."""
    k: int = 10
    mode: Literal["pure", "filter", "rerank"] = "pure"
    clue_constraints:  Dict[str, bool] = field(default_factory=dict)   # {clue_name -> True|False}
    chaos_constraints: Dict[str, bool] = field(default_factory=dict)   # {chaos_name -> True|False}

    # Adversarial / refutation probe annotation — pure metadata for the trace.
    intent: Literal["support", "refute", "explore"] = "support"

    def __post_init__(self):
        if self.k <= 0 or self.k > MAX_K:
            raise ValueError(f"k must be in [1, {MAX_K}], got {self.k}")
        if self.mode not in ("pure", "filter", "rerank"):
            raise ValueError(f"unknown retrieval mode: {self.mode}")


@dataclass
class RetrievedCase:
    case_id: str
    label_idx: int
    label_str: str
    similarity: float
    rerank_score: float                 # ==similarity for pure mode
    clue_present:  List[int]
    chaos_present: List[int]


# ----------------------------------------------------------------------
class Retriever:
    """Validates a :class:`RetrievalQuery` and executes it against FAISS."""

    def __init__(
        self,
        index_path:    Optional[Path] = None,
        sidecar_path:  Optional[Path] = None,
        manifest_path: Optional[Path] = None,
        clue_names:    Optional[Sequence[str]] = None,
        chaos_names:   Optional[Sequence[str]] = None,
    ):
        # Late-binding: read the module-level defaults at *call* time, not
        # at function-definition time. Without this, a caller that has
        # rebound ``DEFAULT_INDEX_PATH`` (e.g. ``run_all_backbones``) is
        # ignored because Python captured the original Path in the default
        # arg slot when the class body was evaluated.
        import faiss
        index_path    = Path(index_path)    if index_path    is not None else DEFAULT_INDEX_PATH
        sidecar_path  = Path(sidecar_path)  if sidecar_path  is not None else DEFAULT_SIDECAR_PATH
        manifest_path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index missing: {index_path}")
        if not sidecar_path.exists():
            raise FileNotFoundError(f"sidecar parquet missing: {sidecar_path}")

        self.index = faiss.read_index(str(index_path))
        self.sidecar = pd.read_parquet(sidecar_path)
        self.manifest = (
            pd.read_json(manifest_path, typ="series").to_dict()
            if manifest_path.exists() else {}
        )

        if clue_names is None or chaos_names is None:
            from CGCL.datasets.constants import CHAOS_LABELS, CLUES_NAMES
            clue_names  = clue_names  or CLUES_NAMES
            chaos_names = chaos_names or CHAOS_LABELS
        self.clue_names  = list(clue_names)
        self.chaos_names = list(chaos_names)

        # Pre-stack matrices for fast vectorised filtering.
        self._clue_matrix  = np.vstack([np.asarray(v, dtype=np.uint8)
                                        for v in self.sidecar["clue_present"]])   # [N, K]
        self._chaos_matrix = np.vstack([np.asarray(v, dtype=np.uint8)
                                        for v in self.sidecar["chaos_present"]])  # [N, 2]

    # ------------------------------------------------------------------
    def search(self, embedding: Sequence[float], query: RetrievalQuery) -> List[RetrievedCase]:
        self._validate_constraints(query)
        emb = np.asarray(embedding, dtype=np.float32)
        if emb.ndim != 1 or emb.shape[0] != self.index.d:
            raise ValueError(
                f"embedding dim {emb.shape} does not match index dim {self.index.d}"
            )
        # Inner-product index expects L2-normalised vectors.
        emb = emb / (np.linalg.norm(emb) + 1e-12)
        emb = emb[None, :]

        # Over-fetch a bit so 'filter' mode still has candidates after culling.
        fetch_k = min(self.index.ntotal, max(query.k * 4, query.k))
        sims, idxs = self.index.search(emb, k=fetch_k)
        sims = sims[0]
        idxs = idxs[0]

        candidates: List[RetrievedCase] = []
        for sim, row_idx in zip(sims, idxs):
            if row_idx < 0:
                continue
            sidecar_row = self.sidecar.iloc[int(row_idx)]
            mismatches = self._count_mismatches(int(row_idx), query)
            if query.mode == "filter" and mismatches > 0:
                continue
            rerank = float(sim) - 0.1 * mismatches if query.mode == "rerank" else float(sim)
            candidates.append(RetrievedCase(
                case_id=str(sidecar_row["case_id"]),
                label_idx=int(sidecar_row["label_idx"]),
                label_str=str(sidecar_row["label_str"]),
                similarity=float(sim),
                rerank_score=rerank,
                clue_present=list(map(int, sidecar_row["clue_present"])),
                chaos_present=list(map(int, sidecar_row["chaos_present"])),
            ))
            if len(candidates) >= query.k and query.mode != "rerank":
                break

        if query.mode == "rerank":
            candidates.sort(key=lambda c: c.rerank_score, reverse=True)
            candidates = candidates[: query.k]

        return candidates

    # ------------------------------------------------------------------
    def _validate_constraints(self, query: RetrievalQuery) -> None:
        for name in query.clue_constraints:
            if name not in self.clue_names:
                raise ValueError(f"unknown clue constraint: {name!r}")
        for name in query.chaos_constraints:
            if name not in self.chaos_names:
                raise ValueError(f"unknown chaos constraint: {name!r}")

    def _count_mismatches(self, row_idx: int, query: RetrievalQuery) -> int:
        misses = 0
        if query.clue_constraints:
            for name, required in query.clue_constraints.items():
                col = self.clue_names.index(name)
                if bool(self._clue_matrix[row_idx, col]) != bool(required):
                    misses += 1
        if query.chaos_constraints:
            for name, required in query.chaos_constraints.items():
                col = self.chaos_names.index(name)
                if bool(self._chaos_matrix[row_idx, col]) != bool(required):
                    misses += 1
        return misses


# ----------------------------------------------------------------------
def load_index(
    index_path:    Optional[Path] = None,
    sidecar_path:  Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Retriever:
    # ``Retriever.__init__`` does the same None-aware late-binding.
    return Retriever(
        index_path=index_path,
        sidecar_path=sidecar_path,
        manifest_path=manifest_path,
    )


def retrieve(
    embedding: Sequence[float],
    filters: Optional[Dict[str, Dict[str, bool]]] = None,
    k: int = 10,
    mode: Literal["pure", "filter", "rerank"] = "pure",
    retriever: Optional[Retriever] = None,
) -> List[RetrievedCase]:
    """
    Functional convenience: build a :class:`RetrievalQuery` and execute it.

    ``filters`` is structured as
    ``{"clue": {clue_name: bool}, "chaos": {chaos_name: bool}}`` to keep the
    LLM-facing JSON shallow.
    """
    if retriever is None:
        retriever = load_index()
    query = RetrievalQuery(
        k=k,
        mode=mode,
        clue_constraints=(filters or {}).get("clue", {}),
        chaos_constraints=(filters or {}).get("chaos", {}),
    )
    return retriever.search(embedding, query)
