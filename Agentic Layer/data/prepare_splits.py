"""
Enrich the existing ``Annotated_data/{train,val,test}.csv`` splits in-place
so the agentic layer can consume them without ever resplitting.

Why this exists
---------------
``CGCL`` was trained on the splits already shipped in
``Annotated_data/``. Generating a fresh lesion-grouped split here would
move some originally-train images into the new test fold and leak the
backbone into evaluation. The only safe option is to keep those CSVs
verbatim and add the columns the agentic layer needs:

* ``binary_label``         — ``benign`` / ``malignant`` derived from
                             ``diagnosis``; rows whose label cannot be
                             mapped are dropped.
* ``is_pathology_confirmed`` (test only) — True when the source ISIC
                             ``*_confirm_type`` column indicates
                             histopathology. Defaults to False if no
                             confirmation column is present.

The enriched files are written to a separate output directory so the
originals stay untouched. By default that directory is the same
``Annotated_data/`` folder with an ``_agentic`` suffix.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from .binary_label_map import add_binary_column, summarise as summarise_binary
from .pathology_subset import mark_pathology


DEFAULT_SOURCE  = Path("Annotated_data")
DEFAULT_OUT     = Path("Agentic Layer/data/splits/existing")


def enrich_split(
    src: Path,
    dst: Path,
    *,
    mark_pathology_col: bool,
    drop_unknown: bool = True,
) -> Dict[str, int]:
    df = pd.read_csv(src)
    n_before = len(df)
    df = add_binary_column(df, drop_unknown=drop_unknown)
    if mark_pathology_col:
        df = mark_pathology(df)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    counts = {
        "n_input":     int(n_before),
        "n_output":    int(len(df)),
        "n_benign":    int((df["binary_label"] == "benign").sum()),
        "n_malignant": int((df["binary_label"] == "malignant").sum()),
    }
    if mark_pathology_col:
        counts["n_pathology_confirmed"] = int(df["is_pathology_confirmed"].sum())
    return counts


def run(
    source_dir: Path = DEFAULT_SOURCE,
    out_dir:    Path = DEFAULT_OUT,
    names: Iterable[str] = ("train", "val", "test"),
) -> Dict[str, Dict[str, int]]:
    report: Dict[str, Dict[str, int]] = {}
    for name in names:
        src = source_dir / f"{name}.csv"
        if not src.exists():
            print(f"[prepare_splits] WARNING: missing {src}", file=sys.stderr)
            continue
        dst = out_dir / f"{name}.csv"
        counts = enrich_split(src, dst, mark_pathology_col=(name == "test"))
        report[name] = {"src": str(src), "dst": str(dst), **counts}
    return report


def _print_report(report: Dict[str, Dict[str, int]]) -> None:
    if not report:
        print("[prepare_splits] no splits found.")
        return
    print(f"{'split':<8} {'in':>6} {'out':>6} {'benign':>8} {'malig':>8} {'patho':>8}  path")
    print("-" * 72)
    for split, c in report.items():
        print(f"{split:<8} {c['n_input']:>6} {c['n_output']:>6} "
              f"{c['n_benign']:>8} {c['n_malignant']:>8} "
              f"{c.get('n_pathology_confirmed', '-'):>8}  {c['dst']}")


def _cli(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Enrich existing Annotated_data splits for the agentic layer "
                    "(adds binary_label; marks pathology on test). Never re-splits.",
    )
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE,
                        help=f"Directory holding the existing CSVs (default: {DEFAULT_SOURCE})")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT,
                        help=f"Where to write the enriched CSVs (default: {DEFAULT_OUT})")
    parser.add_argument("--names", nargs="*", default=["train", "val", "test"],
                        help="Which splits to enrich (default: train val test)")
    parser.add_argument("--summarise", action="store_true",
                        help="Also print the 7-class -> binary mapping table per split")
    args = parser.parse_args(argv)

    report = run(source_dir=args.source_dir, out_dir=args.out_dir, names=args.names)
    _print_report(report)

    if args.summarise:
        for split in args.names:
            src = args.source_dir / f"{split}.csv"
            if not src.exists():
                continue
            print(f"\n[{split}] 7-class -> binary mapping:")
            print(summarise_binary(pd.read_csv(src)).to_string(index=False))


if __name__ == "__main__":
    _cli()
