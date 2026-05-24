"""
Calibrate the aggregator on a validation set of perception records.

Sweeps:
* alpha_perception        in {0.30, 0.45, 0.60, 0.75, 0.90}
* beta_prior              in {0.00, 0.05, 0.10, 0.20}
* tau_abstain             in {0.55, 0.60, 0.65, 0.70, 0.75}
* tau_conf                in {0.30, 0.40, 0.50}
* tau_entropy             in {0.70, 0.80, 0.90, 1.00}

The selection objective is **sensitivity at 90% specificity** on the
non-abstained subset, with a tiebreaker on selective accuracy at 80%
coverage and a hard floor that ECE must not exceed the baseline+0.02.

For each candidate, the retrieved-cases JSON for each validation record
is loaded from disk (one file per image, written by the evaluation runner
in a prior pass). This keeps calibration deterministic and cheap.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..agent.abstain    import AbstainConfig, abstain_check
from ..agent.aggregator import AggregatorConfig, aggregate
from ..perception.record import PerceptionRecord
from .metrics import (
    expected_calibration_error,
    selective_accuracy_curve,
    sensitivity_at_specificity,
)


@dataclass
class CalibrationResult:
    alpha_perception: float
    beta_prior: float
    tau_abstain: float
    tau_conf: float
    tau_entropy: float

    sens_at_spec90: float
    sens_at_spec95: float
    selective_acc_at_cov80: float
    ece: float
    abstain_rate: float


def _load_record_with_cases(records_dir: Path, image_id: str):
    record_path = records_dir / f"{image_id}.record.json"
    cases_path  = records_dir / f"{image_id}.retrieval.json"
    record = PerceptionRecord.from_json(record_path.read_text())
    if cases_path.exists():
        raw = json.loads(cases_path.read_text())
        from ..retrieval.retrieve import RetrievedCase
        cases = [RetrievedCase(**c) for c in raw]
    else:
        cases = []
    return record, cases


def _score_combo(
    records: Sequence[PerceptionRecord],
    case_lists: Sequence[list],
    y_true: np.ndarray,
    agg_cfg: AggregatorConfig,
    abs_cfg: AbstainConfig,
) -> CalibrationResult:
    scores = np.zeros(len(records), dtype=np.float64)
    abstain = np.zeros(len(records), dtype=bool)
    for i, (rec, cases) in enumerate(zip(records, case_lists)):
        agg_result = aggregate(rec, cases, agg_cfg)
        scores[i] = agg_result.score_malignant
        abstain[i] = abstain_check(agg_result, rec, abs_cfg).abstain

    kept = ~abstain
    if kept.sum() == 0:
        return CalibrationResult(
            alpha_perception=agg_cfg.alpha_perception, beta_prior=agg_cfg.beta_prior,
            tau_abstain=abs_cfg.tau_abstain, tau_conf=abs_cfg.tau_conf,
            tau_entropy=abs_cfg.tau_entropy,
            sens_at_spec90=float("nan"), sens_at_spec95=float("nan"),
            selective_acc_at_cov80=float("nan"), ece=float("nan"),
            abstain_rate=1.0,
        )

    spec = sensitivity_at_specificity(y_true[kept], scores[kept])
    curve = selective_accuracy_curve(y_true, scores, abstain)
    cov_to_acc = dict(curve)
    closest_cov = min(cov_to_acc, key=lambda c: abs(c - 0.80))
    return CalibrationResult(
        alpha_perception=agg_cfg.alpha_perception,
        beta_prior=agg_cfg.beta_prior,
        tau_abstain=abs_cfg.tau_abstain,
        tau_conf=abs_cfg.tau_conf,
        tau_entropy=abs_cfg.tau_entropy,
        sens_at_spec90=spec.get(0.90, float("nan")),
        sens_at_spec95=spec.get(0.95, float("nan")),
        selective_acc_at_cov80=cov_to_acc[closest_cov],
        ece=expected_calibration_error(y_true[kept], scores[kept]),
        abstain_rate=float(abstain.mean()),
    )


# ----------------------------------------------------------------------
def calibrate(
    val_csv: Path,
    records_dir: Path,
    out_path: Path,
    image_col: str = "image",
    label_col: str = "binary_label",
    diagnosis_col: str = "diagnosis",
    ece_baseline_ceiling: float = 0.10,
) -> CalibrationResult:
    import pandas as pd
    from ..data.binary_label_map import to_binary_idx

    df = pd.read_csv(val_csv)
    if image_col not in df.columns:
        raise ValueError(f"validation CSV needs the {image_col!r} column")
    if label_col not in df.columns and diagnosis_col not in df.columns:
        raise ValueError(
            f"validation CSV needs either {label_col!r} or {diagnosis_col!r}"
        )

    records = []
    case_lists = []
    y_true: list = []
    for _, row in df.iterrows():
        image_id = str(row[image_col])
        record, cases = _load_record_with_cases(records_dir, image_id)
        records.append(record)
        case_lists.append(cases)
        if label_col in df.columns and pd.notna(row[label_col]):
            y_true.append(1 if str(row[label_col]).lower() == "malignant" else 0)
        else:
            y_true.append(1 if to_binary_idx(row[diagnosis_col], strict=False) == 1 else 0)
    y_true = np.asarray(y_true, dtype=int)

    alpha_grid   = [0.30, 0.45, 0.60, 0.75, 0.90]
    beta_grid    = [0.00, 0.05, 0.10, 0.20]
    tau_a_grid   = [0.55, 0.60, 0.65, 0.70, 0.75]
    tau_c_grid   = [0.30, 0.40, 0.50]
    tau_e_grid   = [0.70, 0.80, 0.90, 1.00]

    results: List[CalibrationResult] = []
    for alpha, beta, ta, tc, te in itertools.product(
            alpha_grid, beta_grid, tau_a_grid, tau_c_grid, tau_e_grid):
        results.append(_score_combo(
            records, case_lists, y_true,
            AggregatorConfig(alpha_perception=alpha, beta_prior=beta),
            AbstainConfig(tau_abstain=ta, tau_conf=tc, tau_entropy=te),
        ))

    def rank_key(r: CalibrationResult):
        if np.isnan(r.sens_at_spec90) or r.ece > ece_baseline_ceiling:
            return (-1, 0.0, 0.0)
        return (1, r.sens_at_spec90, r.selective_acc_at_cov80)

    best = max(results, key=rank_key)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({
            "best": asdict(best),
            "all":  [asdict(r) for r in results],
            "objective": "max sens@spec=0.90 s.t. ECE <= ece_baseline_ceiling",
            "ece_baseline_ceiling": ece_baseline_ceiling,
        }, f, indent=2)
    print(json.dumps(asdict(best), indent=2))
    return best


def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Calibrate the agentic aggregator on a val set")
    parser.add_argument("--val_csv",     required=True, type=Path)
    parser.add_argument("--records_dir", required=True, type=Path,
                        help="Directory with one {image_id}.record.json + "
                             "optional {image_id}.retrieval.json per row")
    parser.add_argument("--out",         required=True, type=Path)
    parser.add_argument("--ece_ceiling", type=float, default=0.10)
    args = parser.parse_args(argv)
    calibrate(args.val_csv, args.records_dir, args.out,
              ece_baseline_ceiling=args.ece_ceiling)


if __name__ == "__main__":
    _cli()
