"""
7-class -> binary label mapping for the agentic evaluation track.

Mapping (per README section 6.2):

    MALIGNANT : MEL, BCC, AKIEC (alias: AK, SCC)
    BENIGN    : NV, BKL, DF, VASC

Rationale and caveats — surface these in any reported numbers:

* ``akiec`` (actinic keratosis / intraepithelial carcinoma) is reported as
  malignant here. ISIC sometimes treats AK separately from SCC; both fall
  in the precancerous-to-malignant continuum and are grouped together.
* ``bkl`` (benign keratosis) bundles SK, solar lentigo and lichen planus-like
  keratosis. SK in particular can mimic melanoma; reviewers will ask about
  the BKL bucket and per-class error rates should be reported separately.
* ``UNK`` is unmapped on purpose — rows with that label must be dropped or
  routed to a separate "unknown" bucket.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import pandas as pd


MALIGNANT_7CLASS = frozenset({"MEL", "BCC", "AKIEC", "AK", "SCC"})
BENIGN_7CLASS    = frozenset({"NV", "BKL", "DF", "VASC"})

BINARY_LABELS = ("benign", "malignant")
BINARY_TO_IDX: Dict[str, int] = {"benign": 0, "malignant": 1}
IDX_TO_BINARY: Dict[int, str] = {0: "benign", 1: "malignant"}


class UnknownLabelError(ValueError):
    """Raised when a row's diagnosis cannot be mapped to a binary class."""


def to_binary(diagnosis: str, strict: bool = True) -> Optional[str]:
    """
    Map one 7-class diagnosis to ``"benign"`` / ``"malignant"``.

    ``strict=False`` returns ``None`` for unknown labels (UNK, blank, etc).
    """
    if diagnosis is None or (isinstance(diagnosis, float) and pd.isna(diagnosis)):
        if strict:
            raise UnknownLabelError("diagnosis is null")
        return None

    key = str(diagnosis).strip().upper()
    if key in MALIGNANT_7CLASS:
        return "malignant"
    if key in BENIGN_7CLASS:
        return "benign"
    if strict:
        raise UnknownLabelError(f"unmapped diagnosis: {diagnosis!r}")
    return None


def to_binary_idx(diagnosis: str, strict: bool = True) -> Optional[int]:
    """Same as :func:`to_binary` but returns the integer index."""
    label = to_binary(diagnosis, strict=strict)
    return None if label is None else BINARY_TO_IDX[label]


def add_binary_column(
    df: pd.DataFrame,
    source_col: str = "diagnosis",
    target_col: str = "binary_label",
    drop_unknown: bool = True,
) -> pd.DataFrame:
    """
    Return a copy of ``df`` with an added binary-label column.

    Rows whose source label cannot be mapped are dropped when
    ``drop_unknown=True`` (the default — matches what evaluation needs).
    """
    out = df.copy()
    out[target_col] = out[source_col].apply(lambda d: to_binary(d, strict=False))
    if drop_unknown:
        n_before = len(out)
        out = out[out[target_col].notna()].reset_index(drop=True)
        n_after = len(out)
        if n_after < n_before:
            print(
                f"[binary_label_map] dropped {n_before - n_after} rows "
                f"with unmappable diagnosis labels"
            )
    return out


def summarise(df: pd.DataFrame, source_col: str = "diagnosis") -> pd.DataFrame:
    """Per-7class -> binary count table — useful in evaluation reports."""
    rows: List[Dict[str, object]] = []
    for value, count in df[source_col].fillna("NA").astype(str).str.upper().value_counts().items():
        mapped = to_binary(value, strict=False)
        rows.append({"source": value, "binary": mapped or "DROP", "n": int(count)})
    return pd.DataFrame(rows).sort_values(["binary", "n"], ascending=[True, False])


def iter_pathology_confirmed(rows: Iterable[Dict[str, object]]) -> Iterable[Dict[str, object]]:
    """
    Yield rows whose ``benign_malignant_confirm_type`` (ISIC field) names a
    histopathology source. Defensive: handles missing column / mixed casing.
    """
    pathology_tokens = {"histopathology", "histology", "biopsy", "single_histology"}
    for row in rows:
        confirm = str(row.get("benign_malignant_confirm_type", "")).strip().lower()
        if any(tok in confirm for tok in pathology_tokens):
            yield row
