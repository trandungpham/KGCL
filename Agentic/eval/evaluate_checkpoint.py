"""
Standalone evaluation of one Phase 3 multi-task checkpoint on the test
split.

Equivalent to the V0 row of ``Agentic.eval.run`` but self-contained —
does not require trained specialists, the disagreement gate, or an LLM.
Useful when you only want the perception model's headline numbers.

What it does:

1. Load the multi-task checkpoint via :class:`PerceptionModel`
   (backbone is auto-detected by ``perception.checkpoint_inspect``).
2. Iterate over ``--test_csv`` and predict every image.
3. Load ground truth: 9 clue presences from ``Annotated_data/Vectors``,
   2 chaos flags from CSV columns, the binary diagnosis from the
   ``diagnosis`` column (via ``data.binary_label_map``).
4. Compute per-concept F1 (using the model's calibrated thresholds for
   clues, 0.5 for chaos), macro F1, ECE, Brier, and diagnosis accuracy
   + AUROC.
5. Write ``report.json`` + ``predictions.csv`` under ``--out_dir``.

CLI:

```
python -m Agentic.eval.evaluate_checkpoint \
    --test_csv   Annotated_data/test.csv \
    --image_dir  Annotated_data/Images \
    --vector_dir Annotated_data/Vectors \
    --checkpoint CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --out_dir    Agentic/eval/results/checkpoint_only
```
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..data.binary_label_map import to_binary_idx
from ..perception.inference  import PerceptionModel
from ..perception.record     import PerceptionRecord

from .bootstrap import bootstrap_ci
from .metrics   import (
    brier_score, expected_calibration_error, macro_f1, per_concept_f1,
    selective_f1_curve,
)


# ----------------------------------------------------------------------
def _predict_all(
    csv_path:   Path,
    image_dir:  Path,
    checkpoint: Path,
    *,
    image_col: str = "image",
    image_ext: str = ".jpg",
    batch_size: int = 16,
    device:    Optional[str] = None,
):
    df = pd.read_csv(csv_path)
    model = PerceptionModel(checkpoint=checkpoint, device=device)
    paths = [image_dir / f"{name}{image_ext}" for name in df[image_col].astype(str)]
    records: List[PerceptionRecord] = []
    for start in range(0, len(paths), batch_size):
        records.extend(model.predict_batch(paths[start:start + batch_size]))
    return df, records, model


def _pack_predictions(records: Sequence[PerceptionRecord]):
    N = len(records)
    T = len(records[0].clues) + len(records[0].chaos)
    p_multi    = np.zeros((N, T), dtype=np.float64)
    conf_multi = np.zeros((N, T), dtype=np.float64)
    diag_prob  = np.zeros(N,      dtype=np.float64)
    diag_pred  = np.zeros(N,      dtype=np.int64)
    image_ids: List[str] = []
    for i, rec in enumerate(records):
        image_ids.append(rec.image_id)
        probs = [c.raw_prob for c in rec.clues] + [c.raw_prob for c in rec.chaos]
        confs = [c.confidence for c in rec.clues] + [c.confidence for c in rec.chaos]
        p_multi[i, :]    = probs
        conf_multi[i, :] = confs
        diag_prob[i]     = rec.diag_prob_malignant
        diag_pred[i]     = 1 if rec.diag_label == "malignant" else 0
    return image_ids, p_multi, conf_multi, diag_prob, diag_pred


def _load_clue_truth(df: pd.DataFrame, vector_dir: Path, n_clues: int) -> np.ndarray:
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


def _load_diag_truth(df: pd.DataFrame) -> np.ndarray:
    out = np.full(len(df), -1, dtype=np.int64)
    if "diagnosis" not in df.columns:
        return out
    for i, raw in enumerate(df["diagnosis"]):
        idx = to_binary_idx(raw, strict=False)
        if idx is not None:
            out[i] = idx
    return out


# ----------------------------------------------------------------------
def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney U formulation, ties handled by mid-ranks."""
    valid = labels >= 0
    scores = scores[valid]; labels = labels[valid]
    pos = labels == 1; neg = labels == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    rank_pos = float(ranks[pos].sum())
    return (rank_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


# ----------------------------------------------------------------------
def evaluate(
    test_csv:   Path,
    image_dir:  Path,
    vector_dir: Path,
    checkpoint: Path,
    out_dir:    Path,
    *,
    batch_size:  int = 16,
    device:      Optional[str] = None,
    n_resamples: int = 1000,
) -> Dict[str, object]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    df, records, model = _predict_all(
        test_csv, image_dir, checkpoint,
        batch_size=batch_size, device=device,
    )
    image_ids, p_multi, conf_multi, diag_prob, diag_pred = _pack_predictions(records)

    clue_names    = [c.name for c in records[0].clues]
    chaos_names   = [c.name for c in records[0].chaos]
    concept_names = clue_names + chaos_names
    n_clues       = len(clue_names)

    clue_truth  = _load_clue_truth(df, vector_dir, n_clues)
    chaos_truth = _load_chaos_truth(df, chaos_names)
    y_truth     = np.concatenate([clue_truth, chaos_truth], axis=1)

    # Per-concept thresholds: model's calibrated clue thresholds + 0.5 for chaos.
    clue_thr   = np.asarray(model.clue_thresholds, dtype=np.float32)
    thresholds = np.concatenate([clue_thr, np.full(len(records[0].chaos), 0.5, dtype=np.float32)])

    f1_map = per_concept_f1(p_multi, y_truth, concept_names, thresholds=thresholds)
    metrics: Dict[str, object] = {
        "per_concept_f1":  f1_map,
        "macro_f1":        f1_map["__macro__"],
        "ece":             expected_calibration_error(p_multi, y_truth),
        "brier":           brier_score(p_multi, y_truth),
        "selective_curve": selective_f1_curve(p_multi, y_truth, conf_multi),
    }

    N = p_multi.shape[0]
    def _macro(*, indices):
        return macro_f1(
            p_multi[indices], y_truth[indices], concept_names,
            thresholds=thresholds,
        )
    metrics["bootstrap_macro_f1"] = bootstrap_ci(_macro, n_items=N, n_resamples=n_resamples).to_dict()

    # ----- Diagnosis ---------------------------------------------------
    diag_truth = _load_diag_truth(df)
    valid_d = diag_truth >= 0
    if valid_d.any():
        d_pred = diag_pred[valid_d]; d_truth = diag_truth[valid_d]
        d_prob = diag_prob[valid_d]
        diag_acc = float((d_pred == d_truth).mean())
        # Balanced acc = mean of per-class recall (handles imbalance).
        rec_pos = float(((d_pred == 1) & (d_truth == 1)).sum() / max(int((d_truth == 1).sum()), 1)) if (d_truth == 1).any() else float("nan")
        rec_neg = float(((d_pred == 0) & (d_truth == 0)).sum() / max(int((d_truth == 0).sum()), 1)) if (d_truth == 0).any() else float("nan")
        metrics["diagnosis"] = {
            "n_evaluated":     int(valid_d.sum()),
            "n_dropped":       int((~valid_d).sum()),
            "accuracy":        diag_acc,
            "balanced_accuracy": float(0.5 * (rec_pos + rec_neg)) if not (np.isnan(rec_pos) or np.isnan(rec_neg)) else float("nan"),
            "recall_malignant": rec_pos,
            "recall_benign":    rec_neg,
            "auroc":           _auroc(d_prob, d_truth),
            "n_malignant":     int((d_truth == 1).sum()),
            "n_benign":        int((d_truth == 0).sum()),
        }
    else:
        metrics["diagnosis"] = {"n_evaluated": 0,
                                "note": "no rows with a mappable diagnosis label"}

    # ----- Predictions CSV --------------------------------------------
    rows: List[Dict[str, object]] = []
    for i, image_id in enumerate(image_ids):
        row: Dict[str, object] = {
            "image":          image_id,
            "diag_pred":      "malignant" if diag_pred[i] else "benign",
            "diag_prob_mal":  float(diag_prob[i]),
            "diag_truth":     ("malignant" if diag_truth[i] == 1
                              else ("benign" if diag_truth[i] == 0 else "")),
        }
        for t, name in enumerate(concept_names):
            row[f"prob:{name}"]   = float(p_multi[i, t])
            row[f"conf:{name}"]   = float(conf_multi[i, t])
            row[f"pred:{name}"]   = int(p_multi[i, t] >= thresholds[t])
            row[f"truth:{name}"]  = int(y_truth[i, t])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)

    summary = {
        "checkpoint":     str(checkpoint),
        "backbone_name":  model.checkpoint_config.backbone_name,
        "img_size":       model.img_size,
        "n_test":         N,
        "concept_names":  list(concept_names),
        "thresholds":     thresholds.tolist(),
        "metrics":        metrics,
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2, default=str))

    # ----- Console summary --------------------------------------------
    print(f"\n=== {checkpoint.name} on {N} test images ===")
    print(f"  backbone         : {summary['backbone_name']}")
    print(f"  macro F1 (11)    : {metrics['macro_f1']:.3f}  "
          f"95% CI [{metrics['bootstrap_macro_f1']['lower']:.3f}, "
          f"{metrics['bootstrap_macro_f1']['upper']:.3f}]")
    print(f"  ECE              : {metrics['ece']:.3f}")
    print(f"  Brier            : {metrics['brier']:.3f}")
    if metrics["diagnosis"].get("n_evaluated"):
        d = metrics["diagnosis"]
        print(f"  diagnosis acc    : {d['accuracy']:.3f}  "
              f"(bal {d['balanced_accuracy']:.3f}, AUROC {d['auroc']:.3f}, "
              f"n={d['n_evaluated']})")
    print(f"\nwrote {out_dir / 'report.json'}")
    print(f"wrote {out_dir / 'predictions.csv'}")
    return summary


# ----------------------------------------------------------------------
def _cli(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate one multi-task checkpoint on the test split.",
    )
    parser.add_argument("--test_csv",   required=True, type=Path)
    parser.add_argument("--image_dir",  required=True, type=Path)
    parser.add_argument("--vector_dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="Phase 3 multi-task checkpoint "
                             "(e.g. CGCL/checkpoints/calibrate/convnext_base/best.ckpt)")
    parser.add_argument("--out_dir",    required=True, type=Path)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device",     type=str, default=None,
                        help="cpu/cuda (default: auto)")
    parser.add_argument("--n_resamples", type=int, default=1000)
    args = parser.parse_args(argv)
    evaluate(
        test_csv=args.test_csv, image_dir=args.image_dir,
        vector_dir=args.vector_dir, checkpoint=args.checkpoint,
        out_dir=args.out_dir,
        batch_size=args.batch_size, device=args.device,
        n_resamples=args.n_resamples,
    )


if __name__ == "__main__":
    _cli()
