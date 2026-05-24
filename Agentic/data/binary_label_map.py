"""
7-class -> binary label mapping (companion to ``binary_label_map.md``).

Today's corpus is binary by construction (``NV`` / ``MEL``). The map
generalises so the agent does not have to be rewritten when the corpus
is extended to the full ISIC 7-class vocabulary.
"""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd


MALIGNANT_SOURCES = frozenset({"MEL", "BCC", "AKIEC", "AK", "SCC"})
BENIGN_SOURCES    = frozenset({"NV", "BKL", "DF", "VASC"})

BINARY_TO_IDX: Dict[str, int] = {"benign": 0, "malignant": 1}
IDX_TO_BINARY: Dict[int, str] = {v: k for k, v in BINARY_TO_IDX.items()}


def to_binary(diagnosis: object, strict: bool = False) -> Optional[str]:
    """Map one source label to ``"benign"`` / ``"malignant"`` / None."""
    if diagnosis is None or (isinstance(diagnosis, float) and pd.isna(diagnosis)):
        return None
    key = str(diagnosis).strip().upper()
    if key in MALIGNANT_SOURCES:
        return "malignant"
    if key in BENIGN_SOURCES:
        return "benign"
    if strict:
        raise ValueError(f"unmapped diagnosis: {diagnosis!r}")
    return None


def to_binary_idx(diagnosis: object, strict: bool = False) -> Optional[int]:
    label = to_binary(diagnosis, strict=strict)
    return None if label is None else BINARY_TO_IDX[label]


def attach_binary_label(
    df: pd.DataFrame,
    source_col: str = "diagnosis",
    target_col: str = "binary_label",
    drop_unmapped: bool = True,
) -> pd.DataFrame:
    out = df.copy()
    out[target_col] = out[source_col].apply(lambda v: to_binary(v, strict=False))
    if drop_unmapped:
        before = len(out)
        out = out[out[target_col].notna()].reset_index(drop=True)
        if len(out) < before:
            print(f"[binary_label_map] dropped {before - len(out)} unmapped rows")
    return out
