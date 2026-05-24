"""
Run the agentic-layer evaluation over every available backbone checkpoint
and aggregate the results into a single comparison table.

Discovery
---------
By default the script globs ``CGCL/checkpoints/calibrate/*/best.ckpt`` —
one checkpoint per backbone family the trainer produced. Override with
``--checkpoints`` to pass an explicit list, or with ``--glob`` to scan a
different pattern.

Per-backbone isolation
----------------------
Each backbone needs its own perception cache (records are embedding-
specific) and its own FAISS index (the embedding dimension differs
between ResNet50 (2048-D) and ConvNeXt (1024-D)). The sweep manages
this by writing to:

    <out_dir>/<tag>/
        records/                       — perception cache (re-encoded once)
        retrieval_index/               — per-backbone FAISS index
            faiss.index, sidecar.parquet, manifest.json
        report.json                    — eval.run output

where ``tag`` is auto-derived from ``checkpoint_inspect(ckpt).backbone_name``
or supplied via the ``--names`` flag (one name per checkpoint).

Aggregation
-----------
After every backbone finishes, the sweep writes:

    <out_dir>/comparison.json   — full nested data (every baseline, every metric)
    <out_dir>/comparison.csv    — flat one-row-per-(backbone, baseline) table

The CSV is the convenient view: open it in any spreadsheet to compare
B1-B7 across backbones side by side.

Failure handling
----------------
A single failing backbone is logged and the sweep continues — the
aggregator marks the offender with ``status: "failed"`` and a brief
error string so the rest of the table is still produced.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from ..agent.aggregator import AggregatorConfig
from ..agent.abstain    import AbstainConfig
from ..agent.loop       import LoopConfig
from ..perception.checkpoint_inspect import inspect_checkpoint
from ..retrieval.build_index import (
    DEFAULT_INDEX_PATH, DEFAULT_MANIFEST_PATH, DEFAULT_SIDECAR_PATH,
    encode_corpus, write_index, sanity_check_self_neighbour,
)
from .run import random_policy_llm, run


DEFAULT_GLOB = "CGCL/checkpoints/calibrate/*/best.ckpt"


# ----------------------------------------------------------------------
def discover_checkpoints(glob_pattern: str) -> List[Path]:
    """Resolve a glob pattern relative to CWD and return sorted matches."""
    matches = sorted(Path().glob(glob_pattern))
    return [p for p in matches if p.is_file()]


def _derive_tag(checkpoint: Path, fallback: str) -> str:
    """
    Use the parent directory name when it carries the backbone tag
    (``checkpoints/calibrate/<backbone>/best.ckpt``); otherwise fall back
    to the inspector-derived backbone name.
    """
    parent = checkpoint.parent.name
    if parent and parent.lower() not in {"checkpoints", "calibrate", "finetune", "pretrain"}:
        return parent
    return fallback


# ----------------------------------------------------------------------
def run_one_backbone(
    checkpoint: Path,
    tag: str,
    *,
    train_csv: Path,
    val_csv:   Path,
    test_csv:  Path,
    image_dir: Path,
    out_dir:   Path,
    llm,
    aggregator_config: Optional[AggregatorConfig] = None,
    abstain_config:    Optional[AbstainConfig] = None,
    loop_config:       Optional[LoopConfig] = None,
    force_encode: bool = False,
    force_index:  bool = False,
    no_sanity:    bool = False,
) -> Dict[str, Any]:
    """Run the full eval pipeline for a single backbone. Returns a report dict."""
    backbone_dir = out_dir / tag
    index_dir    = backbone_dir / "retrieval_index"
    records_dir  = backbone_dir / "records"
    backbone_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)

    cfg = inspect_checkpoint(checkpoint)
    print(f"\n=== {tag}: {cfg.backbone_name} "
          f"(phase={cfg.phase}, last_dim={cfg.last_dim}) ===", flush=True)
    for w in cfg.warnings:
        print(f"  WARN: {w}")

    # --- 1. Build the per-backbone FAISS index ---------------------------
    index_path    = index_dir / "faiss.index"
    sidecar_path  = index_dir / "sidecar.parquet"
    manifest_path = index_dir / "manifest.json"
    if force_index or not (index_path.exists() and sidecar_path.exists()):
        rows = encode_corpus(
            corpus_csv=train_csv,
            image_dir=image_dir,
            checkpoint=checkpoint,
            device=None,
            batch_size=16,
        )
        write_index(
            rows,
            index_path=index_path,
            sidecar_path=sidecar_path,
            manifest_path=manifest_path,
            source_corpus=train_csv,
            checkpoint=checkpoint,
        )
        if not no_sanity:
            sanity_check_self_neighbour(index_path, sidecar_path)
    else:
        print(f"  reusing cached index at {index_path}")

    # --- 2. Point the retrieval loader at this index --------------------
    # ``eval.run.run`` calls ``retrieval.retrieve.load_index()`` with no
    # arguments and that function defaults to DEFAULT_INDEX_PATH. We
    # temporarily monkey-patch those defaults so the sweep stays
    # leakage-safe and each backbone sees only its own corpus.
    from ..retrieval import retrieve as retrieve_mod
    saved = (retrieve_mod.DEFAULT_INDEX_PATH,
             retrieve_mod.DEFAULT_SIDECAR_PATH,
             retrieve_mod.DEFAULT_MANIFEST_PATH)
    retrieve_mod.DEFAULT_INDEX_PATH    = index_path
    retrieve_mod.DEFAULT_SIDECAR_PATH  = sidecar_path
    retrieve_mod.DEFAULT_MANIFEST_PATH = manifest_path

    try:
        report = run(
            train_csv=train_csv, val_csv=val_csv, test_csv=test_csv,
            image_dir=image_dir, checkpoint=checkpoint,
            out_dir=backbone_dir,
            llm=llm,
            aggregator_config=aggregator_config,
            abstain_config=abstain_config,
            loop_config=loop_config,
            cache_subdir="records",
            force_encode=force_encode,
        )
        report["status"] = "ok"
    except Exception as exc:
        report = {
            "status": "failed",
            "error":  f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        print(f"  FAILED: {report['error']}", file=sys.stderr)
    finally:
        # Restore the module defaults so a subsequent caller in the same
        # interpreter session isn't pinned to the last backbone's index.
        retrieve_mod.DEFAULT_INDEX_PATH    = saved[0]
        retrieve_mod.DEFAULT_SIDECAR_PATH  = saved[1]
        retrieve_mod.DEFAULT_MANIFEST_PATH = saved[2]

    report["tag"] = tag
    report["checkpoint"] = str(checkpoint)
    report["backbone"] = cfg.backbone_name
    report["phase"]    = cfg.phase
    return report


# ----------------------------------------------------------------------
def _flatten_for_csv(reports: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """
    One row per (backbone, baseline). Pulls out the headline metrics for
    quick side-by-side comparison.
    """
    rows: List[Dict[str, Any]] = []
    for report in reports:
        if report.get("status") != "ok":
            rows.append({
                "backbone": report.get("backbone") or report.get("tag"),
                "tag":      report.get("tag"),
                "baseline": "-",
                "status":   report.get("status"),
                "error":    report.get("error"),
            })
            continue
        primary = report.get("primary", {}) or {}
        for baseline, pack in primary.items():
            sens = pack.get("sens_at_spec", {}) or {}
            rows.append({
                "backbone": report.get("backbone") or report.get("tag"),
                "tag":      report.get("tag"),
                "baseline": baseline,
                "auroc":           _safe(pack, "auroc", "point"),
                "auroc_lower":     _safe(pack, "auroc", "lower"),
                "auroc_upper":     _safe(pack, "auroc", "upper"),
                "auprc":           _safe(pack, "auprc", "point"),
                "sens_at_spec80":  sens.get(0.80) or sens.get("0.8"),
                "sens_at_spec90":  sens.get(0.90) or sens.get("0.9"),
                "sens_at_spec95":  sens.get(0.95) or sens.get("0.95"),
                "ece":             pack.get("ece"),
                "balanced_acc":    pack.get("balanced_acc"),
                "abstain_rate":    pack.get("abstain_rate"),
                "n_test":          report.get("n_test"),
                "status":          "ok",
            })
    return pd.DataFrame(rows)


def _safe(d: Dict[str, Any], *keys: str) -> Optional[float]:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


# ----------------------------------------------------------------------
def run_all(
    checkpoints: Sequence[Path],
    names:       Optional[Sequence[str]],
    *,
    train_csv: Path,
    val_csv:   Path,
    test_csv:  Path,
    image_dir: Path,
    out_dir:   Path,
    llm=None,
    force_encode: bool = False,
    force_index:  bool = False,
    no_sanity:    bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if names is not None and len(names) != len(checkpoints):
        raise ValueError("--names must match the number of checkpoints")

    reports: List[Dict[str, Any]] = []
    for i, ckpt in enumerate(checkpoints):
        cfg_for_tag = inspect_checkpoint(ckpt).backbone_name
        tag = names[i] if names else _derive_tag(ckpt, fallback=cfg_for_tag)
        report = run_one_backbone(
            checkpoint=ckpt, tag=tag,
            train_csv=train_csv, val_csv=val_csv, test_csv=test_csv,
            image_dir=image_dir, out_dir=out_dir, llm=llm,
            force_encode=force_encode, force_index=force_index,
            no_sanity=no_sanity,
        )
        reports.append(report)

    aggregate = {
        "n_backbones": len(checkpoints),
        "checkpoints": [str(p) for p in checkpoints],
        "reports":     reports,
    }
    (out_dir / "comparison.json").write_text(json.dumps(aggregate, indent=2, default=str))
    flat = _flatten_for_csv(reports)
    flat.to_csv(out_dir / "comparison.csv", index=False)

    print("\n=== sweep complete ===")
    print(flat.to_string(index=False))
    print(f"\nwrote {out_dir / 'comparison.json'}")
    print(f"wrote {out_dir / 'comparison.csv'}")
    return aggregate


# ----------------------------------------------------------------------
def _cli(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train_csv",  required=True, type=Path)
    parser.add_argument("--val_csv",    required=True, type=Path)
    parser.add_argument("--test_csv",   required=True, type=Path)
    parser.add_argument("--image_dir",  required=True, type=Path)
    parser.add_argument("--out_dir",    required=True, type=Path,
                        help="Sweep root — one subdir per backbone")

    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--checkpoints", nargs="+", type=Path,
                     help="Explicit list of checkpoints to evaluate")
    grp.add_argument("--glob", default=DEFAULT_GLOB,
                     help=f"Glob pattern for checkpoints (default: {DEFAULT_GLOB})")

    parser.add_argument("--names", nargs="*", default=None,
                        help="Optional per-backbone tags. Must match the "
                             "checkpoint count when provided.")
    parser.add_argument("--no_llm", action="store_true",
                        help="Skip B6/B7/ablations — deterministic baselines only")
    parser.add_argument("--force_encode", action="store_true",
                        help="Re-encode perception records even if cached")
    parser.add_argument("--force_index", action="store_true",
                        help="Rebuild the per-backbone FAISS index even if present")
    parser.add_argument("--no_sanity", action="store_true",
                        help="Skip the self-neighbour sanity check after index build")
    args = parser.parse_args(argv)

    if args.checkpoints:
        checkpoints = list(args.checkpoints)
    else:
        checkpoints = discover_checkpoints(args.glob)
        if not checkpoints:
            parser.error(
                f"no checkpoints matched glob {args.glob!r}. "
                "Pass --checkpoints or train a backbone first."
            )
        print(f"[run_all_backbones] discovered {len(checkpoints)} checkpoints:")
        for p in checkpoints:
            print(f"  - {p}")

    run_all(
        checkpoints=checkpoints,
        names=args.names,
        train_csv=args.train_csv, val_csv=args.val_csv, test_csv=args.test_csv,
        image_dir=args.image_dir, out_dir=args.out_dir,
        llm=None if args.no_llm else random_policy_llm(),
        force_encode=args.force_encode,
        force_index=args.force_index,
        no_sanity=args.no_sanity,
    )


if __name__ == "__main__":
    _cli()
