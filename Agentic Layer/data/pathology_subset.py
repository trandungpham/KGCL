"""
Identify the pathology-confirmed subset of an evaluation CSV.

ISIC distinguishes labels confirmed by ``histopathology`` from labels assigned
by ``consensus`` (expert agreement) or ``single_image_expert``. Agentic-layer
reports must break out histopathology-confirmed rows separately so that
inflated consensus performance can't mask weaker pathology numbers.

The CSV is expected to carry a confirmation column. Common variants:
``benign_malignant_confirm_type`` (newer ISIC), ``diagnosis_confirm_type``
(older), or ``confirm_type``. The first present column is used.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional, Set

import pandas as pd


PATHOLOGY_TOKENS: Set[str] = {
    "histopathology",
    "histology",
    "biopsy",
    "single_histology",
    "single_image_histopathology",
}

CANDIDATE_COLUMNS = (
    "benign_malignant_confirm_type",
    "diagnosis_confirm_type",
    "confirm_type",
    "confirmation",
)


def _pick_column(df: pd.DataFrame, candidates: Iterable[str] = CANDIDATE_COLUMNS) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def mark_pathology(df: pd.DataFrame, target_col: str = "is_pathology_confirmed") -> pd.DataFrame:
    """
    Return a copy of ``df`` with a boolean ``is_pathology_confirmed`` column.

    When no confirmation column is present the new column is all-False and a
    warning is printed — the caller should treat the whole CSV as
    "consensus / unverified" in that case.
    """
    out = df.copy()
    col = _pick_column(out)
    if col is None:
        out[target_col] = False
        print(
            "[pathology_subset] no confirmation column found; "
            f"defaulted {target_col}=False for all rows."
        )
        return out

    values = out[col].fillna("").astype(str).str.strip().str.lower()
    out[target_col] = values.apply(
        lambda v: any(tok in v for tok in PATHOLOGY_TOKENS)
    )
    return out


def filter_pathology(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the rows that are pathology-confirmed."""
    marked = mark_pathology(df)
    return marked[marked["is_pathology_confirmed"]].reset_index(drop=True)


def split_subsets(df: pd.DataFrame) -> dict:
    """Return ``{'pathology': ..., 'consensus': ...}`` dataframes."""
    marked = mark_pathology(df)
    return {
        "pathology": marked[marked["is_pathology_confirmed"]].reset_index(drop=True),
        "consensus": marked[~marked["is_pathology_confirmed"]].reset_index(drop=True),
    }


def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Mark pathology-confirmed rows in a CSV")
    parser.add_argument("--input",  required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="Where to write the marked CSV")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.input)
    marked = mark_pathology(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    marked.to_csv(args.output, index=False)
    counts = marked["is_pathology_confirmed"].value_counts().to_dict()
    print(f"pathology_confirmed=True : {counts.get(True, 0)}")
    print(f"pathology_confirmed=False: {counts.get(False, 0)}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    _cli()
