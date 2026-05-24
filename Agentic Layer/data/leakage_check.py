"""
Image-level leakage audit for the agentic evaluation track.

Checks two things:

1. **Cross-split overlap.** No image (or lesion group) appears in more than
   one of {train, val, test}.
2. **Phase pre-exposure.** No image in the agentic test split was seen by
   Phase 1, Phase 2, or Phase 3 training. We rely on the user pointing at
   the CSVs (or directories) used by each phase.

Exit status:

* returns ``LeakageReport`` with ``ok=True`` and zero offending sets, or
* prints the offending sets and raises ``LeakageError`` (CLI: exit code 1).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Set

import pandas as pd


class LeakageError(RuntimeError):
    """Raised when a leakage check finds overlapping image sets."""


@dataclass
class LeakageReport:
    cross_split_overlap: Dict[str, Set[str]] = field(default_factory=dict)
    phase_overlap:       Dict[str, Set[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not (self.cross_split_overlap or self.phase_overlap)

    def summary(self) -> str:
        if self.ok:
            return "leakage check passed — no overlapping image sets found."
        lines: List[str] = []
        for k, v in self.cross_split_overlap.items():
            lines.append(f"cross-split  {k}: {len(v)} overlapping images")
        for k, v in self.phase_overlap.items():
            lines.append(f"phase-leak   {k}: {len(v)} overlapping images")
        return "\n".join(lines)


def _read_image_ids(path: Path, image_col: str = "image") -> Set[str]:
    df = pd.read_csv(path)
    if image_col not in df.columns:
        raise ValueError(f"{path}: missing image column {image_col!r}")
    return set(df[image_col].astype(str).str.strip().tolist())


def check_cross_split(
    split_paths: Dict[str, Path],
    image_col: str = "image",
) -> Dict[str, Set[str]]:
    image_sets = {name: _read_image_ids(p, image_col=image_col) for name, p in split_paths.items()}
    overlaps: Dict[str, Set[str]] = {}
    names = list(image_sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = image_sets[a] & image_sets[b]
            if inter:
                overlaps[f"{a}∩{b}"] = inter
    return overlaps


def check_phase_exposure(
    test_path: Path,
    phase_paths: Iterable[Path],
    image_col: str = "image",
) -> Dict[str, Set[str]]:
    test_ids = _read_image_ids(test_path, image_col=image_col)
    overlaps: Dict[str, Set[str]] = {}
    for p in phase_paths:
        if not p.exists():
            print(f"[leakage_check] WARNING: phase path missing: {p}", file=sys.stderr)
            continue
        phase_ids = _read_image_ids(p, image_col=image_col)
        inter = test_ids & phase_ids
        if inter:
            overlaps[p.name] = inter
    return overlaps


def run(
    split_paths: Dict[str, Path],
    phase_paths: Iterable[Path] = (),
    image_col: str = "image",
    raise_on_fail: bool = True,
) -> LeakageReport:
    report = LeakageReport(
        cross_split_overlap=check_cross_split(split_paths, image_col=image_col),
        phase_overlap=check_phase_exposure(
            split_paths.get("test", next(iter(split_paths.values()))),
            phase_paths,
            image_col=image_col,
        ),
    )
    print(report.summary())
    if raise_on_fail and not report.ok:
        raise LeakageError("leakage detected — see report above")
    return report


def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Audit train/val/test for image leakage")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val",   type=Path, required=True)
    parser.add_argument("--test",  type=Path, required=True)
    parser.add_argument("--phase_csv", type=Path, nargs="*", default=(),
                        help="Phase 1/2/3 training CSVs to check against test")
    parser.add_argument("--image_col", default="image")
    parser.add_argument("--soft", action="store_true",
                        help="Print the report but exit 0 even on failure")
    args = parser.parse_args(argv)

    try:
        run(
            {"train": args.train, "val": args.val, "test": args.test},
            phase_paths=args.phase_csv,
            image_col=args.image_col,
            raise_on_fail=not args.soft,
        )
    except LeakageError:
        sys.exit(1)


if __name__ == "__main__":
    _cli()
