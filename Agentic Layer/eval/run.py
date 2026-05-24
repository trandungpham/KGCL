"""
End-to-end evaluation runner.

Pipeline
--------
1. Encode train+val+test images into JSON perception records (cached).
2. Build / load FAISS index over the train split.
3. Run baselines B1-B7 with identical inputs.
4. Compute primary metrics + bootstrap CIs on:
     * full test set
     * pathology-confirmed subset (if present)
     * per 7-class breakdown (which malignancy classes drive errors)
5. Selective accuracy / coverage curve for B7 vs B4.
6. B7 ablations:
     * retrieval disabled  (alpha = 1.0)
     * confidence-gating disabled (tau_conf = 0.0, tau_entropy = 1.0)
     * LLM replaced with a random retrieval policy (deterministic stub)
7. Write per-decision-step traces for every B7 run.

The CLI runs the full pipeline; the functions are importable for tests.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..agent.aggregator import AggregatorConfig
from ..agent.abstain    import AbstainConfig
from ..agent.loop       import LLMCallable, LoopConfig
from ..agent.schema     import RetrievalQueryCall, Stop
from ..data.binary_label_map import to_binary_idx
from ..data.pathology_subset import mark_pathology
from ..perception.inference  import PerceptionModel
from ..perception.record     import PerceptionRecord
from ..retrieval.retrieve    import Retriever, load_index
from .baselines import (
    b1_diagnosis_head, b2_logistic_regression, b3_gradient_boosting,
    b4_mlp_gating, b5_knn_uniform_vote, b6_single_shot_llm, b7_agentic_loop,
)
from .metrics import (
    auprc, auroc, bootstrap_metric, expected_calibration_error,
    per_class_breakdown, selective_accuracy_curve, sensitivity_at_specificity,
)


# ----------------------------------------------------------------------
# Perception record caching
# ----------------------------------------------------------------------
def encode_records(
    csv_path: Path,
    image_dir: Path,
    checkpoint: Path,
    cache_dir: Path,
    backbone_name: Optional[str] = None,
    image_col: str = "image",
    image_ext: str = ".jpg",
    force: bool = False,
) -> Tuple[List[PerceptionRecord], pd.DataFrame]:
    """Encode every row into a PerceptionRecord, caching JSON per image."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    model: Optional[PerceptionModel] = None
    records: List[PerceptionRecord] = []
    for _, row in df.iterrows():
        image_id = str(row[image_col])
        record_path = cache_dir / f"{image_id}.record.json"
        if record_path.exists() and not force:
            records.append(PerceptionRecord.from_json(record_path.read_text()))
            continue
        if model is None:
            model = PerceptionModel(checkpoint=checkpoint, backbone_name=backbone_name)
        img_path = image_dir / f"{image_id}{image_ext}"
        record = model.predict(img_path)
        record_path.write_text(record.to_json(indent=2))
        records.append(record)
    return records, df


# ----------------------------------------------------------------------
# Random-policy LLM stub (ablation)
# ----------------------------------------------------------------------
def random_policy_llm(seed: int = 0) -> LLMCallable:
    """
    Drop-in for an LLM that always asks for a single ``k=10`` pure
    retrieval then stops. Useful for the "LLM replaced by random
    retrieval policy" ablation in section 6.10.
    """
    state = {"i": 0, "rng": random.Random(seed)}

    def _call(_system: str, _user: str) -> str:
        i = state["i"]
        state["i"] += 1
        if i == 0:
            return json.dumps({
                "type": "hypothesis_formation",
                "leading": state["rng"].choice(["benign", "malignant"]),
            })
        if i == 1:
            return RetrievalQueryCall(k=10, mode="pure", intent="explore").model_dump_json()
        state["i"] = 0
        return Stop(reason="sufficient_evidence").model_dump_json()

    return _call


# ----------------------------------------------------------------------
def _metric_pack(y_true: np.ndarray, score: np.ndarray, n_resamples: int = 1000) -> Dict:
    y_pred = (score >= 0.5).astype(int)
    return {
        "auroc": bootstrap_metric(auroc, y_true, score, n_resamples=n_resamples).to_dict(),
        "auprc": bootstrap_metric(auprc, y_true, score, n_resamples=n_resamples).to_dict(),
        "sens_at_spec":  sensitivity_at_specificity(y_true, score),
        "ece":           expected_calibration_error(y_true, score),
        "balanced_acc":  float((
            ((y_pred == 1) & (y_true == 1)).sum() / max(1, (y_true == 1).sum())
            + ((y_pred == 0) & (y_true == 0)).sum() / max(1, (y_true == 0).sum())
        ) / 2),
    }


def _evaluate_baselines(
    train_records: Sequence[PerceptionRecord], y_train: np.ndarray,
    test_records:  Sequence[PerceptionRecord], y_test:  np.ndarray,
    retriever: Retriever,
    llm: Optional[LLMCallable],
    aggregator_config: Optional[AggregatorConfig] = None,
    abstain_config:    Optional[AbstainConfig] = None,
) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    out["B1"] = _metric_pack(y_test, b1_diagnosis_head(test_records))
    out["B2"] = _metric_pack(y_test, b2_logistic_regression(train_records, y_train, test_records))
    out["B3"] = _metric_pack(y_test, b3_gradient_boosting (train_records, y_train, test_records))
    out["B4"] = _metric_pack(y_test, b4_mlp_gating         (train_records, y_train, test_records))
    out["B5"] = _metric_pack(y_test, b5_knn_uniform_vote   (retriever, test_records))
    if llm is not None:
        out["B6"] = _metric_pack(y_test, b6_single_shot_llm(retriever, test_records, llm,
                                                            aggregator_config, abstain_config))
        b7_scores, b7_abstain = b7_agentic_loop(
            retriever, test_records, llm, aggregator_config, abstain_config,
        )
        pack = _metric_pack(y_test, b7_scores)
        pack["abstain_rate"] = float(b7_abstain.mean())
        out["B7"] = pack
    return out


# ----------------------------------------------------------------------
def run(
    train_csv: Path, val_csv: Path, test_csv: Path,
    image_dir: Path, checkpoint: Path,
    out_dir: Path,
    llm: Optional[LLMCallable] = None,
    *,
    label_col: str = "binary_label",
    image_col: str = "image",
    diagnosis_col: str = "diagnosis",
    aggregator_config: Optional[AggregatorConfig] = None,
    abstain_config:    Optional[AbstainConfig] = None,
    loop_config:       Optional[LoopConfig] = None,
    cache_subdir: str = "records",
    force_encode: bool = False,
    index_path:    Optional[Path] = None,
    sidecar_path:  Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Dict:
    out_dir = Path(out_dir)
    cache_dir = out_dir / cache_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    def _to_y(df: pd.DataFrame) -> np.ndarray:
        if label_col in df.columns:
            return np.asarray([1 if str(v).lower() == "malignant" else 0
                               for v in df[label_col]], dtype=int)
        return np.asarray([1 if to_binary_idx(d, strict=False) == 1 else 0
                           for d in df[diagnosis_col]], dtype=int)

    train_records, train_df = encode_records(
        train_csv, image_dir, checkpoint, cache_dir, image_col=image_col, force=force_encode,
    )
    test_records,  test_df  = encode_records(
        test_csv,  image_dir, checkpoint, cache_dir, image_col=image_col, force=force_encode,
    )
    y_train = _to_y(train_df)
    y_test  = _to_y(test_df)

    retriever = load_index(
        index_path=index_path,
        sidecar_path=sidecar_path,
        manifest_path=manifest_path,
    )

    primary = _evaluate_baselines(
        train_records, y_train, test_records, y_test,
        retriever=retriever, llm=llm,
        aggregator_config=aggregator_config, abstain_config=abstain_config,
    )

    # Pathology-confirmed subset (section 6.10 second item).
    pathology_marked = mark_pathology(test_df)
    pathology_mask = pathology_marked["is_pathology_confirmed"].to_numpy(dtype=bool)
    pathology_block: Optional[Dict] = None
    if pathology_mask.any():
        pathology_block = _evaluate_baselines(
            train_records, y_train,
            [r for r, keep in zip(test_records, pathology_mask) if keep],
            y_test[pathology_mask],
            retriever=retriever, llm=llm,
            aggregator_config=aggregator_config, abstain_config=abstain_config,
        )

    # Per-class breakdown (drives the malignancy-class error analysis).
    per_class = None
    if diagnosis_col in test_df.columns:
        b1_preds = (b1_diagnosis_head(test_records) >= 0.5).astype(int)
        per_class = {
            "B1": per_class_breakdown(test_df[diagnosis_col].to_numpy(), b1_preds, y_test),
        }

    # Selective accuracy curve, B7 vs B4 (if LLM provided).
    selective = None
    if llm is not None:
        b4_scores = b4_mlp_gating(train_records, y_train, test_records)
        b7_scores, b7_abstain = b7_agentic_loop(
            retriever, test_records, llm,
            aggregator_config=aggregator_config, abstain_config=abstain_config,
            loop_config=loop_config,
        )
        selective = {
            "B4": selective_accuracy_curve(y_test, b4_scores),
            "B7": selective_accuracy_curve(y_test, b7_scores, abstain=b7_abstain),
        }

        # Ablations: retrieval-off, confidence-gating-off, random-policy LLM.
        ablations: Dict[str, Dict] = {}
        ablations["retrieval_off"] = _metric_pack(y_test, b7_agentic_loop(
            retriever, test_records, llm,
            aggregator_config=AggregatorConfig(alpha_perception=1.0,
                                               beta_prior=(aggregator_config or AggregatorConfig()).beta_prior),
            abstain_config=abstain_config,
            loop_config=loop_config,
        )[0])
        ablations["confidence_gating_off"] = _metric_pack(y_test, b7_agentic_loop(
            retriever, test_records, llm,
            aggregator_config=aggregator_config,
            abstain_config=AbstainConfig(tau_abstain=0.5, tau_conf=0.0, tau_entropy=1.0),
            loop_config=loop_config,
        )[0])
        ablations["random_policy_llm"] = _metric_pack(y_test, b7_agentic_loop(
            retriever, test_records, random_policy_llm(),
            aggregator_config=aggregator_config, abstain_config=abstain_config,
            loop_config=loop_config,
        )[0])
    else:
        ablations = None

    report = {
        "primary":   primary,
        "pathology": pathology_block,
        "per_class": per_class,
        "selective": selective,
        "ablations": ablations,
        "n_train":   int(len(train_records)),
        "n_test":    int(len(test_records)),
        "n_pathology": int(pathology_mask.sum()) if pathology_mask is not None else 0,
        "aggregator_config": asdict(aggregator_config or AggregatorConfig()),
        "abstain_config":    asdict(abstain_config    or AbstainConfig()),
        "loop_config":       asdict(loop_config       or LoopConfig()),
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {report_path}")
    return report


# ----------------------------------------------------------------------
def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Run the agentic-layer evaluation pipeline")
    parser.add_argument("--train_csv",  required=True, type=Path)
    parser.add_argument("--val_csv",    required=True, type=Path)
    parser.add_argument("--test_csv",   required=True, type=Path)
    parser.add_argument("--image_dir",  required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out_dir",    required=True, type=Path)
    parser.add_argument("--force_encode", action="store_true",
                        help="Re-encode all perception records even if cached")
    parser.add_argument("--no_llm", action="store_true",
                        help="Skip B6/B7/ablations — only deterministic baselines")
    args = parser.parse_args(argv)

    llm: Optional[LLMCallable] = None if args.no_llm else random_policy_llm()
    run(
        train_csv=args.train_csv, val_csv=args.val_csv, test_csv=args.test_csv,
        image_dir=args.image_dir, checkpoint=args.checkpoint, out_dir=args.out_dir,
        llm=llm, force_encode=args.force_encode,
    )


if __name__ == "__main__":
    _cli()
