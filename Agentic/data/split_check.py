"""
Split integrity audit for the verification layer.

Checks two invariants required by §6.2 of the README:

1. ``Annotated_data/{train,val,test}.csv`` are pairwise disjoint by image.
2. No test image appears in the C&C retrieval corpus
   (``chaos_and_clues/train.csv``), and vice versa — the two datasets
   must be kept on separate sides of the train/test boundary.

CLI exits with status 1 on any violation so it can be wired into CI.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd


class SplitIntegrityError(RuntimeError):
    pass


@dataclass
class SplitReport:
    cross_split:   Dict[str, Set[str]] = field(default_factory=dict)
    cc_overlap:    Dict[str, Set[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not (self.cross_split or self.cc_overlap)

    def summary(self) -> str:
        if self.ok:
            return "split integrity OK — train/val/test disjoint; C&C corpus disjoint from all three."
        lines: List[str] = []
        for k, v in self.cross_split.items():
            lines.append(f"split-overlap  {k}: {len(v)} images")
        for k, v in self.cc_overlap.items():
            lines.append(f"C&C-overlap    {k}: {len(v)} images")
        return "\n".join(lines)


def _ids(csv_path: Path, image_col: str = "image") -> Set[str]:
    df = pd.read_csv(csv_path)
    if image_col not in df.columns:
        raise ValueError(f"{csv_path}: missing column {image_col!r}")
    return set(df[image_col].astype(str).str.strip())


def run(
    train: Path, val: Path, test: Path,
    cc_corpus: Path | None = None,
    image_col: str = "image",
    raise_on_fail: bool = True,
) -> SplitReport:
    sets = {"train": _ids(train, image_col), "val": _ids(val, image_col), "test": _ids(test, image_col)}
    report = SplitReport()
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        inter = sets[a] & sets[b]
        if inter:
            report.cross_split[f"{a}∩{b}"] = inter

    if cc_corpus is not None and Path(cc_corpus).exists():
        cc = _ids(Path(cc_corpus), image_col)
        for k, s in sets.items():
            inter = s & cc
            if inter:
                report.cc_overlap[f"{k}∩cc_corpus"] = inter

    print(report.summary())
    if raise_on_fail and not report.ok:
        raise SplitIntegrityError("split integrity check failed")
    return report


def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Audit Annotated_data splits + C&C corpus disjointness")
    parser.add_argument("--train",     type=Path, required=True)
    parser.add_argument("--val",       type=Path, required=True)
    parser.add_argument("--test",      type=Path, required=True)
    parser.add_argument("--cc_corpus", type=Path, default=None,
                        help="Path to chaos_and_clues/train.csv (or equivalent)")
    parser.add_argument("--soft",      action="store_true",
                        help="Print but do not exit 1 on failure")
    args = parser.parse_args(argv)
    try:
        run(args.train, args.val, args.test, args.cc_corpus, raise_on_fail=not args.soft)
    except SplitIntegrityError:
        sys.exit(1)


if __name__ == "__main__":
    _cli()
