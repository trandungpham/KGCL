"""
Verify zero overlap between the C&C specialist corpus and the
465-image Annotated_data dataset (README §6.2).

Two checks:

* **Filename overlap** — image ids appearing in both CSVs.
* **Content overlap** — sha256 over the first N bytes of the JPEG
  catches the case where the same image was filed under a different
  name. Off by default (it is slow and usually unnecessary on this
  dataset), enable with ``--content_check``.

Exit status 1 on any non-empty overlap so this can run in CI.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Set

import pandas as pd


@dataclass
class OverlapReport:
    by_filename: Set[str] = field(default_factory=set)
    by_content:  Dict[str, List[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not (self.by_filename or self.by_content)

    def summary(self) -> str:
        if self.ok:
            return "C&C corpus is disjoint from Annotated_data (filename + optional content)."
        lines: List[str] = []
        if self.by_filename:
            lines.append(f"filename overlap: {len(self.by_filename)} ids")
            for x in sorted(self.by_filename)[:10]:
                lines.append(f"   {x}")
        if self.by_content:
            lines.append(f"content overlap: {len(self.by_content)} hashes shared")
            for h, names in list(self.by_content.items())[:10]:
                lines.append(f"   {h[:12]}…  {names}")
        return "\n".join(lines)


def _ids(csv: Path, image_col: str = "image") -> Set[str]:
    return set(pd.read_csv(csv)[image_col].astype(str).str.strip())


def _content_hashes(image_dir: Path, ids: Iterable[str], image_ext: str = ".jpg",
                    head_bytes: int = 1 << 18) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for image_id in ids:
        p = image_dir / f"{image_id}{image_ext}"
        if not p.exists():
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            h.update(f.read(head_bytes))
        out[image_id] = h.hexdigest()
    return out


def run(
    cc_csv:        Path,
    cc_image_dir:  Path,
    target_csvs:   Iterable[Path],
    target_image_dirs: Iterable[Path],
    *,
    content_check: bool = False,
    raise_on_fail: bool = True,
) -> OverlapReport:
    cc_ids = _ids(cc_csv)
    target_ids: Set[str] = set()
    for csv in target_csvs:
        target_ids |= _ids(csv)

    report = OverlapReport()
    report.by_filename = cc_ids & target_ids

    if content_check:
        cc_hashes = _content_hashes(cc_image_dir, cc_ids)
        target_hashes: Dict[str, str] = {}
        for csv, idir in zip(target_csvs, target_image_dirs):
            target_hashes.update(_content_hashes(idir, _ids(csv)))
        cc_index: Dict[str, List[str]] = {}
        for name, h in cc_hashes.items():
            cc_index.setdefault(h, []).append(f"cc:{name}")
        for name, h in target_hashes.items():
            if h in cc_index:
                report.by_content.setdefault(h, []).extend(cc_index[h] + [f"target:{name}"])

    print(report.summary())
    if raise_on_fail and not report.ok:
        raise RuntimeError("C&C / target overlap detected; specialist training corpus is leaking")
    return report


# ----------------------------------------------------------------------
def _cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cc_csv",        required=True, type=Path)
    parser.add_argument("--cc_image_dir",  required=True, type=Path)
    parser.add_argument("--target_csv",    required=True, type=Path, nargs="+",
                        help="Annotated_data/{train,val,test}.csv (one or more)")
    parser.add_argument("--target_image_dir", required=True, type=Path, nargs="+")
    parser.add_argument("--content_check", action="store_true")
    parser.add_argument("--soft",          action="store_true")
    args = parser.parse_args(argv)
    if len(args.target_image_dir) == 1 and len(args.target_csv) > 1:
        args.target_image_dir = list(args.target_image_dir) * len(args.target_csv)
    try:
        run(
            cc_csv=args.cc_csv, cc_image_dir=args.cc_image_dir,
            target_csvs=args.target_csv, target_image_dirs=args.target_image_dir,
            content_check=args.content_check,
            raise_on_fail=not args.soft,
        )
    except RuntimeError:
        sys.exit(1)


if __name__ == "__main__":
    _cli()
