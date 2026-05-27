"""
End-to-end evaluation driver for V0-V5 (README §6.10).

Pipeline:

1. Cache perception records for every test image (one JSON per image).
2. Cache specialist predictions for every test image (one CSV row per
   image with 11 (prob, conf) pairs).
3. Pack into [N, T] arrays.
4. (Optionally) tune ensemble weights and gate thresholds on the val
   split. If a frozen config is supplied, skip tuning and use it.
5. Run V0-V5 on the test arrays.
6. Score every variant; bootstrap macro F1, disagree-subset macro F1,
   adjudication rate, abstention informativeness.
7. Write ``report.json`` + ``comparison.csv``.

LLM variants (V5) need an :class:`LLMCallable`. The CLI has a
``--no_llm`` flag that runs only V0-V4 so the pipeline is testable
without an LLM dependency.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..adjudicator.llm_client import LLMCallable
from ..ensemble import (
    DisagreementGate, GateConfig,
    ensemble_agree, default_weights, tune_weights_brier, tune_thresholds,
    EnsembleVariantResult, run_v0, run_v1, run_v2, run_v3, run_v4, run_v5,
    V5Config,
)
from ..perception.inference  import PerceptionModel
from ..perception.record     import PerceptionRecord
from ..specialists.ensemble  import SpecialistEnsemble

from .bootstrap import bootstrap_ci
from .metrics   import (
    abstention_informativeness, adjudication_rate, brier_score,
    disagree_subset_metrics, expected_calibration_error,
    macro_f1, per_concept_f1, selective_f1_curve,
)


# ----------------------------------------------------------------------
# Caching
# ----------------------------------------------------------------------
def encode_perception(
    csv_path: Path, image_dir: Path, checkpoint: Path,
    cache_dir: Path, *, image_col: str = "image", image_ext: str = ".jpg",
    force: bool = False,
) -> Tuple[List[PerceptionRecord], pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    model: Optional[PerceptionModel] = None
    out: List[PerceptionRecord] = []
    for _, row in df.iterrows():
        image_id = str(row[image_col])
        cache = cache_dir / f"{image_id}.record.json"
        if cache.exists() and not force:
            out.append(PerceptionRecord.from_json(cache.read_text()))
            continue
        if model is None:
            model = PerceptionModel(checkpoint=checkpoint)
        rec = model.predict(image_dir / f"{image_id}{image_ext}")
        cache.write_text(rec.to_json(indent=2))
        out.append(rec)
    return out, df


def encode_specialists(
    csv_path: Path, image_dir: Path, specialist_dir: Path,
    cache_dir: Path, *, image_col: str = "image", image_ext: str = ".jpg",
    force: bool = False,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / "specialist_predictions.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    df = pd.read_csv(csv_path)
    ensemble = SpecialistEnsemble(ckpt_dir=specialist_dir)
    image_paths = [image_dir / f"{name}{image_ext}" for name in df[image_col].astype(str)]
    batches = []
    chunk = 16
    for start in range(0, len(image_paths), chunk):
        recs = ensemble.predict_batch(image_paths[start:start + chunk])
        batches.extend(recs)
    rows = []
    for image_id, preds in zip(df[image_col].astype(str), batches):
        row: Dict[str, object] = {"image": image_id}
        for sp in preds:
            row[f"prob:{sp.name}"] = sp.prob
            row[f"conf:{sp.name}"] = sp.confidence
            row[f"kind:{sp.name}"] = sp.kind
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_parquet(cache, index=False)
    return out


# ----------------------------------------------------------------------
def _pack(
    records: Sequence[PerceptionRecord],
    spec_df: pd.DataFrame,
    concept_names: Sequence[str],
    concept_kinds: Sequence[str],
):
    N, T = len(records), len(concept_names)
    p_multi    = np.zeros((N, T), dtype=np.float64)
    conf_multi = np.zeros((N, T), dtype=np.float64)
    p_spec     = np.zeros((N, T), dtype=np.float64)
    conf_spec  = np.zeros((N, T), dtype=np.float64)
    diag_label = np.zeros(N, dtype=object)
    diag_prob  = np.zeros(N, dtype=np.float64)
    image_ids: List[str] = []
    spec_by_id = {row["image"]: row for row in spec_df.to_dict("records")}

    for i, rec in enumerate(records):
        image_ids.append(rec.image_id)
        p_multi[i, :]    = rec.p_multi_vector()
        conf_multi[i, :] = rec.conf_multi_vector()
        diag_label[i]    = rec.diag_label
        diag_prob[i]     = rec.diag_prob_malignant
        row = spec_by_id.get(rec.image_id)
        if row is None:
            p_spec[i, :] = np.nan; conf_spec[i, :] = np.nan
            continue
        for t, name in enumerate(concept_names):
            v = row.get(f"prob:{name}", np.nan)
            c = row.get(f"conf:{name}", np.nan)
            p_spec[i, t]    = float(v) if v is not None else np.nan
            conf_spec[i, t] = float(c) if c is not None else np.nan
    return image_ids, p_multi, conf_multi, p_spec, conf_spec, diag_label, diag_prob


def _load_clue_truth(df: pd.DataFrame, vector_dir: Path,
                     n_clues: int) -> np.ndarray:
    out = np.zeros((len(df), n_clues), dtype=np.uint8)
    for i, name in enumerate(df["vector_name"].astype(str)):
        path = vector_dir / name
        if not path.exists():
            continue
        v = np.load(path).astype(np.uint8)
        out[i, :len(v)] = v
    return out


def _load_chaos_truth(df: pd.DataFrame, chaos_names: Sequence[str]) -> np.ndarray:
    out = np.zeros((len(df), len(chaos_names)), dtype=np.uint8)
    for j, name in enumerate(chaos_names):
        if name in df.columns:
            out[:, j] = df[name].astype(bool).astype(np.uint8).to_numpy()
    return out


def _truth_matrix(df: pd.DataFrame, vector_dir: Path,
                  concept_names: Sequence[str], concept_kinds: Sequence[str]) -> np.ndarray:
    n_clues = sum(1 for k in concept_kinds if k == "clue")
    clue_truth  = _load_clue_truth(df, vector_dir, n_clues)
    chaos_names = [n for n, k in zip(concept_names, concept_kinds) if k == "chaos"]
    chaos_truth = _load_chaos_truth(df, chaos_names)
    return np.concatenate([clue_truth, chaos_truth], axis=1)


# ----------------------------------------------------------------------
def _evaluate(
    result:  EnsembleVariantResult,
    y_truth: np.ndarray,
    concept_names: Sequence[str],
    *,
    disagree_baseline_mask: Optional[np.ndarray] = None,
    n_resamples: int = 1000,
) -> Dict[str, object]:
    pack: Dict[str, object] = {"variant": result.name, "extras": result.extras}
    pack["per_concept_f1"] = per_concept_f1(result.p_final, y_truth, concept_names)
    pack["macro_f1"]       = pack["per_concept_f1"]["__macro__"]
    pack["ece"]            = expected_calibration_error(result.p_final, y_truth)
    pack["brier"]          = brier_score(result.p_final, y_truth)
    pack["selective_curve"]= selective_f1_curve(result.p_final, y_truth, result.conf_final)

    # Bootstrap macro F1 over images.
    N, T = result.p_final.shape
    def _macro(*, indices):
        return macro_f1(result.p_final[indices], y_truth[indices], concept_names)
    pack["bootstrap_macro_f1"] = bootstrap_ci(_macro, n_items=N, n_resamples=n_resamples).to_dict()

    # Disagree-subset metrics, anchored on the V5/V3 mask so all variants
    # are scored on the SAME cells (otherwise V0 has no disagree mask).
    if disagree_baseline_mask is not None:
        pack["disagree_subset"] = disagree_subset_metrics(
            result.p_final, y_truth, concept_names, disagree_baseline_mask,
        )
    # Abstention informativeness only applies when V5 was actually run.
    abs_mask = (result.provenance == "abstain") if hasattr(result.provenance, "__eq__") else None
    if abs_mask is not None and abs_mask.any():
        pack["abstention"] = abstention_informativeness(result.p_final, y_truth, abs_mask)
    return pack


def _flat_csv(reports: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    rows = []
    for name, r in reports.items():
        rows.append({
            "variant":              name,
            "macro_f1":             r["macro_f1"],
            "macro_f1_lower":       r["bootstrap_macro_f1"]["lower"],
            "macro_f1_upper":       r["bootstrap_macro_f1"]["upper"],
            "ece":                  r["ece"],
            "brier":                r["brier"],
            "adjudication_rate":    r["extras"].get("adjudication_rate"),
            "n_llm_calls":          r["extras"].get("n_llm_calls"),
            "disagree_macro_f1":    r.get("disagree_subset", {}).get("f1", {}).get("__macro__"),
            "disagree_support":     r.get("disagree_subset", {}).get("support_total"),
            "abst_err_in_abstain":  r.get("abstention", {}).get("err_rate_in_abstain"),
            "abst_err_in_kept":     r.get("abstention", {}).get("err_rate_in_kept"),
            "abst_informativeness": r.get("abstention", {}).get("informativeness_gap"),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
def run(
    val_csv:    Path,
    test_csv:   Path,
    image_dir:  Path,
    vector_dir: Path,
    checkpoint: Path,
    specialist_dir: Path,
    out_dir:    Path,
    *,
    llm: Optional[LLMCallable] = None,
    target_adjudication_rate: float = 0.20,
    disagreement_penalty: float = 0.5,
    llm_model_name: Optional[str] = None,
    n_resamples: int = 1000,
    force_encode: bool = False,
):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    val_perception_dir   = out_dir / "val/records"
    val_spec_dir         = out_dir / "val/specialists"
    test_perception_dir  = out_dir / "test/records"
    test_spec_dir        = out_dir / "test/specialists"
    trace_dir            = out_dir / "test/traces"

    # ----- Val: encode + tune weights & tau -------------------------
    val_records, val_df = encode_perception(val_csv, image_dir, checkpoint,
                                            val_perception_dir, force=force_encode)
    val_spec_df         = encode_specialists(val_csv, image_dir, specialist_dir,
                                              val_spec_dir, force=force_encode)
    concept_names = val_records[0].concept_names()
    concept_kinds = (["clue"] * len(val_records[0].clues)
                     + ["chaos"] * len(val_records[0].chaos))
    _, p_multi_val, conf_multi_val, p_spec_val, conf_spec_val, _, _ = _pack(
        val_records, val_spec_df, concept_names, concept_kinds,
    )
    y_val = _truth_matrix(val_df, vector_dir, concept_names, concept_kinds)
    weights = tune_weights_brier(p_multi_val, p_spec_val, y_val)
    gate    = DisagreementGate.tune_for_target_rate(
        p_multi_val, p_spec_val, concept_names,
        target_overall_rate=target_adjudication_rate, per_concept=True,
    )

    # ----- Test: encode -------------------------------------------------
    test_records, test_df = encode_perception(test_csv, image_dir, checkpoint,
                                               test_perception_dir, force=force_encode)
    test_spec_df          = encode_specialists(test_csv, image_dir, specialist_dir,
                                                test_spec_dir, force=force_encode)
    image_ids, p_multi, conf_multi, p_spec, conf_spec, diag_label, diag_prob = _pack(
        test_records, test_spec_df, concept_names, concept_kinds,
    )
    y_test = _truth_matrix(test_df, vector_dir, concept_names, concept_kinds)

    # ----- Run variants -------------------------------------------------
    print("\n=== variants ===", flush=True)
    results: Dict[str, EnsembleVariantResult] = {}
    results["V0"] = run_v0(p_multi, conf_multi)
    results["V1"] = run_v1(p_multi, conf_multi, p_spec, conf_spec)
    results["V2"] = run_v2(p_multi, conf_multi, p_spec, conf_spec, weights)
    results["V3"] = run_v3(p_multi, conf_multi, p_spec, conf_spec, weights, gate,
                            disagreement_penalty=disagreement_penalty)
    results["V4"] = run_v4(p_multi, conf_multi, p_spec, conf_spec, weights, gate,
                            concept_names=concept_names,
                            disagreement_penalty=disagreement_penalty)
    if llm is not None:
        results["V5"] = run_v5(
            image_ids=image_ids,
            p_multi=p_multi, conf_multi=conf_multi,
            p_spec=p_spec, conf_spec=conf_spec,
            diag_label=diag_label, diag_prob=diag_prob,
            concept_names=concept_names, concept_kinds=concept_kinds,
            weights=weights, gate=gate, llm=llm,
            cfg=V5Config(
                disagreement_penalty=disagreement_penalty,
                llm_model_name=llm_model_name,
                trace_dir=str(trace_dir),
            ),
        )

    # Use the V3/V5 mask as the disagree-subset baseline so every variant
    # is scored on the same cells when comparing disagree-case F1.
    disagree_mask = results.get("V5", results["V3"]).adjudicate_mask

    reports: Dict[str, Dict[str, object]] = {}
    for name, res in results.items():
        reports[name] = _evaluate(
            res, y_test, concept_names,
            disagree_baseline_mask=disagree_mask, n_resamples=n_resamples,
        )

    # ----- Provenance + summary ---------------------------------------
    summary = {
        "target_adjudication_rate": target_adjudication_rate,
        "weights_per_concept":  weights.tolist(),
        "tau_per_concept":      gate.cfg.tau.tolist(),
        "concept_names":        list(concept_names),
        "concept_kinds":        list(concept_kinds),
        "llm_model_name":       llm_model_name,
        "adjudication_summary": adjudication_rate(disagree_mask, concept_names),
        "reports":              reports,
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2, default=str))
    flat = _flat_csv(reports)
    (out_dir / "comparison.csv").write_text(flat.to_csv(index=False))

    print("\n=== summary ===")
    print(flat.to_string(index=False))
    print(f"\nwrote {out_dir / 'report.json'}")
    print(f"wrote {out_dir / 'comparison.csv'}")
    return summary


# ----------------------------------------------------------------------
def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate V0-V5 on the held-out test split")
    parser.add_argument("--val_csv",        required=True, type=Path)
    parser.add_argument("--test_csv",       required=True, type=Path)
    parser.add_argument("--image_dir",      required=True, type=Path)
    parser.add_argument("--vector_dir",     required=True, type=Path)
    parser.add_argument("--checkpoint",     required=True, type=Path,
                        help="Phase 3 multi-task checkpoint")
    parser.add_argument("--specialist_dir", required=True, type=Path,
                        help="Directory of trained specialist .ckpt files")
    parser.add_argument("--out_dir",        required=True, type=Path)
    parser.add_argument("--target_adjudication_rate", type=float, default=0.20)
    parser.add_argument("--disagreement_penalty",     type=float, default=0.5)
    parser.add_argument("--n_resamples",    type=int, default=1000)
    parser.add_argument("--force_encode",   action="store_true")
    parser.add_argument("--no_llm",         action="store_true",
                        help="Skip V5; the CLI does not bundle an LLM stub by design.")
    args = parser.parse_args(argv)
    run(
        val_csv=args.val_csv, test_csv=args.test_csv,
        image_dir=args.image_dir, vector_dir=args.vector_dir,
        checkpoint=args.checkpoint, specialist_dir=args.specialist_dir,
        out_dir=args.out_dir,
        llm=None,
        target_adjudication_rate=args.target_adjudication_rate,
        disagreement_penalty=args.disagreement_penalty,
        n_resamples=args.n_resamples, force_encode=args.force_encode,
    )


if __name__ == "__main__":
    _cli()
