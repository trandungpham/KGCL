"""
Retrieval tool for the optional sanity check (README §3.3).

The agent never reaches into FAISS directly. The deterministic sanity
check picks the *k* nearest neighbours that share an annotated clue,
computes the centroid, and reports whether the input embedding lies
within a tuned distance threshold. The threshold lives in the verifier
config; this module only returns retrieved cases + distances.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from .build_index import (
    DEFAULT_INDEX_PATH, DEFAULT_MANIFEST_PATH, DEFAULT_SIDECAR_PATH,
)


@dataclass
class RetrievalQuery:
    k: int = 10
    require_clue:   Optional[str] = None     # restrict to rows with this clue present
    require_chaos:  Optional[str] = None
    # No diagnosis filter — the C&C index does not carry diagnosis labels.


@dataclass
class RetrievedCase:
    case_id: str
    similarity:   float
    clue_present:  List[int]
    chaos_present: List[int]


# ----------------------------------------------------------------------
class Retriever:
    """Loads the FAISS index + sidecar; serves :class:`RetrievalQuery` calls."""

    def __init__(
        self,
        index_path:    Optional[Path] = None,
        sidecar_path:  Optional[Path] = None,
        manifest_path: Optional[Path] = None,
        clue_names:    Optional[Sequence[str]] = None,
        chaos_names:   Optional[Sequence[str]] = None,
    ):
        import faiss
        # Late-binding so callers that pass explicit paths override the
        # module defaults, and ``None`` falls back to the defaults at
        # call time (not at function-definition time).
        index_path    = Path(index_path)    if index_path    is not None else DEFAULT_INDEX_PATH
        sidecar_path  = Path(sidecar_path)  if sidecar_path  is not None else DEFAULT_SIDECAR_PATH
        manifest_path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index missing: {index_path}")
        if not sidecar_path.exists():
            raise FileNotFoundError(f"sidecar parquet missing: {sidecar_path}")

        self.index   = faiss.read_index(str(index_path))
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

        self._clue_matrix  = np.vstack([np.asarray(v, dtype=np.uint8)
                                        for v in self.sidecar["clue_present"]])
        self._chaos_matrix = np.vstack([np.asarray(v, dtype=np.uint8)
                                        for v in self.sidecar["chaos_present"]])

    # ------------------------------------------------------------------
    def search(self, embedding: Sequence[float], query: RetrievalQuery) -> List[RetrievedCase]:
        if query.require_clue and query.require_clue not in self.clue_names:
            raise ValueError(f"unknown clue: {query.require_clue!r}")
        if query.require_chaos and query.require_chaos not in self.chaos_names:
            raise ValueError(f"unknown chaos: {query.require_chaos!r}")

        emb = np.asarray(embedding, dtype=np.float32)
        emb = emb / (np.linalg.norm(emb) + 1e-12)
        emb = emb[None, :]
        fetch_k = min(self.index.ntotal, max(query.k * 4, query.k))
        sims, idxs = self.index.search(emb, k=fetch_k)
        sims, idxs = sims[0], idxs[0]

        out: List[RetrievedCase] = []
        for sim, row_idx in zip(sims, idxs):
            if row_idx < 0:
                continue
            if query.require_clue:
                col = self.clue_names.index(query.require_clue)
                if not self._clue_matrix[row_idx, col]:
                    continue
            if query.require_chaos:
                col = self.chaos_names.index(query.require_chaos)
                if not self._chaos_matrix[row_idx, col]:
                    continue
            row = self.sidecar.iloc[int(row_idx)]
            out.append(RetrievedCase(
                case_id=str(row["case_id"]),
                similarity=float(sim),
                clue_present=list(map(int, row["clue_present"])),
                chaos_present=list(map(int, row["chaos_present"])),
            ))
            if len(out) >= query.k:
                break
        return out


def load_index(
    index_path:    Optional[Path] = None,
    sidecar_path:  Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Retriever:
    return Retriever(index_path=index_path, sidecar_path=sidecar_path, manifest_path=manifest_path)
