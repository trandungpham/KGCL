"""
End-to-end evaluation driver for V0-V7 (README §6.11).

Pipeline
--------
1. Load the held-out test split.
2. Encode every test image once into a :class:`PerceptionRecord`
   (cached as JSON under ``<out_dir>/records/``).
3. Run each variant on every record. Each variant emits a
   :class:`VerifiedRecord` with per-clue status, adjusted confidence,
   and a case-level abstain flag.
4. Score every variant:
     * per-clue F1 (raw vs. confirmed-only) with bootstrap CIs,
     * flag precision / recall,
     * ECE + Brier on adjusted confidences,
     * selective F1 vs. coverage curve,
     * Stage D case-flag precision.
5. Write per-image traces (one JSON per (variant, image)) and a single
   ``report.json`` plus a flat ``comparison.csv``.

LLM variants (V4-V7) need an :class:`LLMCallable`. The CLI accepts a
``--no_llm`` flag that runs only V0-V3 so the pipeline is testable
without an LLM dependency.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..agent.aggregator import AggregatorConfig
from ..agent.schema     import VerifiedRecord
from ..agent.verifier   import LLMCallable, VerifierConfig
from ..baselines        import (
    v0_noop, v1_confidence_threshold, v2_rule_stage_a, v3_rule_stage_a_and_d,
    v4_llm_stage_a, v5_llm_stage_d, v6_llm_full, v7_llm_full_plus_retrieval,
)
from ..data.binary_label_map import to_binary_idx
from ..perception.inference  import PerceptionModel
from ..perception.record     import PerceptionRecord
from ..retrieval.retrieve    import Retriever, load_index

from .bootstrap import bootstrap_ci
from .metrics   import (
    brier_score, expected_calibration_error, flag_precision, per_clue_f1,
    selective_clue_f1_curve, stage_d_flag_precision,
)


# ----------------------------------------------------------------------
# Record cache
# ----------------------------------------------------------------------
def encode_records(
    csv_path: Path, image_dir: Path, checkpoint: Path,
    cache_dir: Path, *, image_col: str = "image", image_ext: str = ".jpg",
    force: bool = False,
) -> Tuple[List[PerceptionRecord], pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    model: Optional[PerceptionModel] = None
    records: List[PerceptionRecord] = []
    for _, row in df.iterrows():
        image_id = str(row[image_col])
        cache = cache_dir / f"{image_id}.record.json"
        if cache.exists() and not force:
            records.append(PerceptionRecord.from_json(cache.read_text()))
            continue
        if model is None:
            model = PerceptionModel(checkpoint=checkpoint)
        rec = model.predict(image_dir / f"{image_id}{image_ext}")
        cache.write_text(rec.to_json(indent=2))
        records.append(rec)
    return records, df


# ----------------------------------------------------------------------
# Ground-truth loaders for the 465-image dataset
# ----------------------------------------------------------------------
def load_clue_truth(df: pd.DataFrame, vector_dir: Path, clue_names: Sequence[str]) -> np.ndarray:
    """[N, K] uint8 — load the npy vectors referenced by the CSV."""
    out = np.zeros((len(df), len(clue_names)), dtype=np.uint8)
    for i, name in enumerate(df["vector_name"].astype(str)):
        path = vector_dir / name
        if not path.exists():
            print(f"[load_clue_truth] missing vector: {path}", file=sys.stderr)
            continue
        v = np.load(path).astype(np.uint8)
        out[i, :len(v)] = v
    return out


def load_chaos_truth(df: pd.DataFrame, chaos_cols=("structure_is_chaotic", "colour_is_chaotic")) -> np.ndarray:
    out = np.zeros((len(df), len(chaos_cols)), dtype=np.uint8)
    for j, col in enumerate(chaos_cols):
        if col in df.columns:
            out[:, j] = df[col].astype(bool).astype(np.uint8).to_numpy()
    return out


def load_diagnosis_truth(df: pd.DataFrame, diagnosis_col: str = "diagnosis") -> np.ndarray:
    return np.asarray(
        [1 if to_binary_idx(d, strict=False) == 1 else 0 for d in df[diagnosis_col]],
        dtype=np.uint8,
    )


# ----------------------------------------------------------------------
# Variant runner
# ----------------------------------------------------------------------
VariantFn = Callable[[PerceptionRecord], VerifiedRecord]


def _stack_outputs(records: Sequence[PerceptionRecord],
                   verified: Sequence[VerifiedRecord],
                   clue_names: Sequence[str]):
    """Pack the per-image VerifiedRecords into [N, K] arrays for metrics."""
    N, K = len(records), len(clue_names)
    pred_present = np.zeros((N, K), dtype=np.uint8)
    pred_status  = np.full((N, K), "confirmed", dtype=object)
    raw_conf     = np.zeros((N, K), dtype=np.float32)
    adj_conf     = np.zeros((N, K), dtype=np.float32)
    diag_pred    = np.zeros(N, dtype=np.uint8)
    case_abstain = np.zeros(N, dtype=bool)
    for i, (rec, ver) in enumerate(zip(records, verified)):
        by_name = {c.name: c for c in ver.clues}
        for k, name in enumerate(clue_names):
            c = by_name.get(name)
            if c is None:
                pred_present[i, k] = int(rec.clues[k].is_present)
                raw_conf[i, k]     = rec.clues[k].confidence
                adj_conf[i, k]     = rec.clues[k].confidence
                continue
            pred_present[i, k] = int(c.is_present)
            pred_status[i, k]  = c.status
            raw_conf[i, k]     = c.raw_confidence
            adj_conf[i, k]     = c.adjusted_confidence
        diag_pred[i]    = 1 if ver.diagnosis_label == "malignant" else 0
        case_abstain[i] = bool(ver.case_abstain)
    return pred_present, pred_status, raw_conf, adj_conf, diag_pred, case_abstain


def _evaluate(
    variant_name:  str,
    records:       Sequence[PerceptionRecord],
    verified:      Sequence[VerifiedRecord],
    clue_names:    Sequence[str],
    truth_clue:    np.ndarray,
    truth_diag:    np.ndarray,
    *,
    n_resamples:   int = 1000,
) -> Dict[str, object]:
    pred_present, pred_status, raw_conf, adj_conf, diag_pred, case_abstain = \
        _stack_outputs(records, verified, clue_names)
    correctness = (pred_present == truth_clue).astype(np.uint8)

    # Per-clue F1 raw (no filtering) and confirmed-only.
    f1_raw = per_clue_f1(pred_present, truth_clue, clue_names)
    confirmed_mask = (pred_status == "confirmed")
    f1_conf = per_clue_f1(pred_present, truth_clue, clue_names,
                          confirmed_only_mask=confirmed_mask)

    # Flagging precision / recall.
    flag = flag_precision(pred_status, pred_present, truth_clue)

    # ECE / Brier on adjusted confidence.
    ece_raw  = expected_calibration_error(raw_conf, correctness)
    ece_adj  = expected_calibration_error(adj_conf, correctness)
    brier_raw = brier_score(raw_conf, correctness)
    brier_adj = brier_score(adj_conf, correctness)

    # Selective curve.
    curve = selective_clue_f1_curve(pred_present, truth_clue, adj_conf)

    # Case-level Stage-D-aware view.
    stage_d = stage_d_flag_precision(case_abstain, (diag_pred == truth_diag))

    # Bootstrap CIs on the headline numbers (macro F1, flag precision,
    # adjusted ECE). Stratify per-image by diagnosis truth so per-class
    # proportions stay stable.
    def _macro_f1(*, indices):
        sub_pred = pred_present[indices]; sub_truth = truth_clue[indices]
        return per_clue_f1(sub_pred, sub_truth, clue_names)["__macro__"]

    def _flag_prec(*, indices):
        return flag_precision(pred_status[indices], pred_present[indices],
                              truth_clue[indices])["precision"]

    def _adj_ece(*, indices):
        return expected_calibration_error(adj_conf[indices],
                                          correctness[indices])

    boot_macro = bootstrap_ci(_macro_f1, n_items=len(records), strata=truth_diag,
                              n_resamples=n_resamples).to_dict()
    boot_flag  = bootstrap_ci(_flag_prec, n_items=len(records), strata=truth_diag,
                              n_resamples=n_resamples).to_dict()
    boot_ece   = bootstrap_ci(_adj_ece,   n_items=len(records), strata=truth_diag,
                              n_resamples=n_resamples).to_dict()

    return {
        "variant":            variant_name,
        "n":                  len(records),
        "per_clue_f1_raw":          f1_raw,
        "per_clue_f1_confirmed":    f1_conf,
        "flag":                     flag,
        "ece_raw":                  ece_raw,
        "ece_adjusted":             ece_adj,
        "brier_raw":                brier_raw,
        "brier_adjusted":           brier_adj,
        "selective_clue_f1_curve":  curve,
        "stage_d":                  stage_d,
        "bootstrap": {
            "macro_f1":       boot_macro,
            "flag_precision": boot_flag,
            "adj_ece":        boot_ece,
        },
    }


# ----------------------------------------------------------------------
def _build_variants(
    llm: Optional[LLMCallable],
    retriever: Optional[Retriever],
    v1_tau: float,
    aggregator_cfg: Optional[AggregatorConfig],
    verifier_cfg:   Optional[VerifierConfig],
) -> Dict[str, VariantFn]:
    """Curry every variant down to ``record -> verified``."""
    variants: Dict[str, VariantFn] = {
        "V0": lambda r: v0_noop(r, cfg=aggregator_cfg),
        "V1": lambda r: v1_confidence_threshold(r, tau=v1_tau, cfg=aggregator_cfg),
        "V2": lambda r: v2_rule_stage_a(r, cfg=aggregator_cfg),
        "V3": lambda r: v3_rule_stage_a_and_d(r, cfg=aggregator_cfg),
    }
    if llm is not None:
        variants["V4"] = lambda r: v4_llm_stage_a(r, llm=llm, cfg=verifier_cfg)
        variants["V5"] = lambda r: v5_llm_stage_d(r, llm=llm, cfg=verifier_cfg)
        variants["V6"] = lambda r: v6_llm_full(r, llm_stage_a=llm, llm_stage_d=llm,
                                               cfg=verifier_cfg)
        if retriever is not None:
            variants["V7"] = lambda r: v7_llm_full_plus_retrieval(
                r, llm_stage_a=llm, llm_stage_d=llm,
                retriever=retriever, cfg=verifier_cfg,
            )
    return variants


def _flat_csv(reports: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    rows = []
    for name, r in reports.items():
        b = r["bootstrap"]
        rows.append({
            "variant":          name,
            "n":                r["n"],
            "macro_f1_raw":     r["per_clue_f1_raw"]["__macro__"],
            "macro_f1_conf":    r["per_clue_f1_confirmed"]["__macro__"],
            "macro_f1_point":   b["macro_f1"]["point"],
            "macro_f1_lower":   b["macro_f1"]["lower"],
            "macro_f1_upper":   b["macro_f1"]["upper"],
            "flag_rate":        r["flag"]["flag_rate"],
            "flag_precision":   b["flag_precision"]["point"],
            "flag_prec_lower":  b["flag_precision"]["lower"],
            "flag_prec_upper":  b["flag_precision"]["upper"],
            "flag_recall":      r["flag"]["recall"],
            "ece_raw":          r["ece_raw"],
            "ece_adjusted":     b["adj_ece"]["point"],
            "ece_adj_lower":    b["adj_ece"]["lower"],
            "ece_adj_upper":    b["adj_ece"]["upper"],
            "brier_raw":        r["brier_raw"],
            "brier_adjusted":   r["brier_adjusted"],
            "case_flag_rate":   r["stage_d"]["case_flag_rate"],
            "case_flag_prec":   r["stage_d"]["case_flag_precision"],
            "selective_diag":   r["stage_d"]["selective_diag_acc"],
        })
    return pd.DataFrame(rows)


def _persist_traces(verifier_outputs: Dict[str, List[VerifiedRecord]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for variant, recs in verifier_outputs.items():
        variant_dir = out_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        for vr in recs:
            (variant_dir / f"{vr.image_id}.trace.json").write_text(
                json.dumps(vr.model_dump(), indent=2, default=str)
            )


# ----------------------------------------------------------------------
def run(
    test_csv:   Path,
    image_dir:  Path,
    vector_dir: Path,
    checkpoint: Path,
    out_dir:    Path,
    *,
    llm:           Optional[LLMCallable] = None,
    retriever:     Optional[Retriever]   = None,
    v1_tau:        float = 0.50,
    aggregator_cfg: Optional[AggregatorConfig] = None,
    verifier_cfg:   Optional[VerifierConfig]   = None,
    n_resamples:    int = 1000,
    force_encode:   bool = False,
) -> Dict[str, object]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir   = out_dir / "records"
    traces_dir  = out_dir / "traces"

    records, df = encode_records(test_csv, image_dir, checkpoint, cache_dir,
                                 force=force_encode)
    clue_names = [c.name for c in records[0].clues]
    truth_clue = load_clue_truth(df, vector_dir, clue_names)
    truth_diag = load_diagnosis_truth(df)

    variants = _build_variants(llm, retriever, v1_tau, aggregator_cfg, verifier_cfg)
    verifier_outputs: Dict[str, List[VerifiedRecord]] = {}
    reports: Dict[str, Dict[str, object]] = {}
    for name, fn in variants.items():
        print(f"\n=== {name} ===", flush=True)
        vs = [fn(r) for r in records]
        verifier_outputs[name] = vs
        reports[name] = _evaluate(name, records, vs, clue_names,
                                  truth_clue, truth_diag, n_resamples=n_resamples)

    _persist_traces(verifier_outputs, traces_dir)
    flat = _flat_csv(reports)
    (out_dir / "comparison.csv").write_text(flat.to_csv(index=False))
    (out_dir / "report.json").write_text(json.dumps(reports, indent=2, default=str))

    print("\n=== summary ===")
    print(flat.to_string(index=False))
    print(f"\nwrote {out_dir / 'report.json'}")
    print(f"wrote {out_dir / 'comparison.csv'}")
    return {"variants": list(variants), "reports": reports}


# ----------------------------------------------------------------------
def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate V0-V7 verification baselines on the held-out test split")
    parser.add_argument("--test_csv",   required=True, type=Path)
    parser.add_argument("--image_dir",  required=True, type=Path)
    parser.add_argument("--vector_dir", required=True, type=Path,
                        help="Directory containing the 9-clue .npy ground-truth vectors")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out_dir",    required=True, type=Path)
    parser.add_argument("--no_llm",     action="store_true",
                        help="Skip V4-V7. The CLI does NOT include a stub LLM by design — "
                             "wire one in programmatically (see docs/HOWTO.md §6).")
    parser.add_argument("--use_retrieval", action="store_true",
                        help="Load the C&C retrieval index for V7 (requires faiss + a built index)")
    parser.add_argument("--v1_tau",     type=float, default=0.50)
    parser.add_argument("--n_resamples", type=int, default=1000)
    parser.add_argument("--force_encode", action="store_true")
    args = parser.parse_args(argv)

    retriever = load_index() if args.use_retrieval else None
    run(
        test_csv=args.test_csv, image_dir=args.image_dir, vector_dir=args.vector_dir,
        checkpoint=args.checkpoint, out_dir=args.out_dir,
        llm=None,                              # use the programmatic API for V4-V7
        retriever=retriever,
        v1_tau=args.v1_tau,
        n_resamples=args.n_resamples,
        force_encode=args.force_encode,
    )


if __name__ == "__main__":
    _cli()
