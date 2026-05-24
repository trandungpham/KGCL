"""
Lesion-grouped train/val/test split.

Random per-image splits leak: multiple dermoscopic images of the same
lesion frequently land in different folds and inflate test metrics. This
module groups by ``lesion_id`` (HAM10000 / ISIC field) and uses
``sklearn.model_selection.GroupShuffleSplit`` so each lesion appears in
exactly one fold.

For rows missing a lesion_id we fall back to the per-image identifier so
the row is still placed in a single fold (its own group of size one).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .binary_label_map import add_binary_column


def _coalesce_group_id(row: pd.Series, lesion_col: str, image_col: str) -> str:
    lesion = row.get(lesion_col)
    if pd.isna(lesion) or str(lesion).strip() == "":
        return f"_solo::{row[image_col]}"
    return str(lesion).strip()


def attach_lesion_ids(
    annotations: pd.DataFrame,
    metadata: pd.DataFrame,
    image_col: str = "image",
    lesion_col: str = "lesion_id",
) -> pd.DataFrame:
    """
    Left-join ``metadata[image_col, lesion_col]`` onto ``annotations``.

    The annotations CSV here doesn't carry lesion_id; ISIC's metadata file
    does. The join leaves rows without a match (the lesion_id will be NaN)
    so the caller can decide whether to drop them or treat them as singletons.
    """
    if lesion_col in annotations.columns:
        return annotations.copy()

    meta = metadata[[image_col, lesion_col]].drop_duplicates(image_col)
    return annotations.merge(meta, on=image_col, how="left")


def lesion_grouped_split(
    df: pd.DataFrame,
    image_col: str = "image",
    lesion_col: str = "lesion_id",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Three-way lesion-grouped split (train / val / test).

    The val fold is carved out of the remaining train portion using a
    second :class:`GroupShuffleSplit`, so no lesion ever crosses folds.
    """
    if image_col not in df.columns:
        raise ValueError(f"missing image column {image_col!r}")

    df = df.reset_index(drop=True).copy()
    df["_group"] = df.apply(_coalesce_group_id, axis=1, args=(lesion_col, image_col))

    groups = df["_group"].to_numpy()

    test_splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    rest_idx, test_idx = next(test_splitter.split(df, groups=groups))

    rest_groups = groups[rest_idx]
    relative_val_size = val_size / (1.0 - test_size) if (1.0 - test_size) > 0 else val_size
    val_splitter = GroupShuffleSplit(
        n_splits=1, test_size=relative_val_size, random_state=random_state + 1,
    )
    train_local, val_local = next(val_splitter.split(rest_idx, groups=rest_groups))
    train_idx = rest_idx[train_local]
    val_idx   = rest_idx[val_local]

    splits = {
        "train": df.iloc[train_idx].drop(columns=["_group"]).reset_index(drop=True),
        "val":   df.iloc[val_idx].drop(columns=["_group"]).reset_index(drop=True),
        "test":  df.iloc[test_idx].drop(columns=["_group"]).reset_index(drop=True),
    }

    _assert_disjoint(splits, image_col=image_col, group_field=df.loc[:, ["_group", image_col]])
    return splits


def _assert_disjoint(splits: Dict[str, pd.DataFrame], image_col: str, group_field: pd.DataFrame) -> None:
    image_sets = {name: set(part[image_col]) for name, part in splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        common = image_sets[a] & image_sets[b]
        if common:
            raise RuntimeError(
                f"lesion-grouped split leaked {len(common)} images between {a} and {b}"
            )

    image_to_group = dict(zip(group_field[image_col], group_field["_group"]))
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        ga = {image_to_group[i] for i in image_sets[a]}
        gb = {image_to_group[i] for i in image_sets[b]}
        if ga & gb:
            raise RuntimeError(
                f"lesion-grouped split leaked {len(ga & gb)} lesion groups "
                f"between {a} and {b}"
            )


def write_splits(splits: Dict[str, pd.DataFrame], out_dir: Path | str) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for name, df in splits.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        paths[name] = path
    return paths


def summarise(splits: Dict[str, pd.DataFrame], label_col: str = "binary_label") -> pd.DataFrame:
    """Per-split / per-class count table for the reproducibility log."""
    rows = []
    for name, part in splits.items():
        for label, n in part[label_col].value_counts().items():
            rows.append({"split": name, "label": label, "n": int(n)})
        rows.append({"split": name, "label": "TOTAL", "n": len(part)})
    return pd.DataFrame(rows)


def _cli(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build lesion-grouped binary splits.")
    parser.add_argument("--annotations", required=True, type=Path,
                        help="Source CSV with 7-class diagnosis column")
    parser.add_argument("--metadata", type=Path, default=None,
                        help="ISIC metadata CSV providing lesion_id")
    parser.add_argument("--out", required=True, type=Path,
                        help="Output directory for {train,val,test}.csv")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--val_size",  type=float, default=0.1)
    parser.add_argument("--seed",      type=int,   default=42)
    args = parser.parse_args(argv)

    df = pd.read_csv(args.annotations)
    df = add_binary_column(df, drop_unknown=True)

    if args.metadata is not None and args.metadata.exists():
        meta = pd.read_csv(args.metadata)
        df = attach_lesion_ids(df, meta)

    splits = lesion_grouped_split(
        df,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
    )
    paths = write_splits(splits, args.out)
    print(summarise(splits).to_string(index=False))
    print()
    for name, path in paths.items():
        print(f"  {name:<5} -> {path}")


if __name__ == "__main__":
    _cli()
