"""
================================================================================
Ablation Study Runner
================================================================================
Runs a fixed set of ablation experiments to measure the contribution of each
component of the ARCC framework. Each variant removes or disables exactly one
component while keeping everything else identical to the full model.

Ablation variants
-----------------
full          Complete ARCC: pretrain + finetune + calibrate with all components
no_pretrain   Skip Phase 1; initialise Phase 2 from ImageNet weights only
no_spatial    Phase 1 without spatial mask alignment (lambda_align=0)
no_chaos      No chaos supervision in either phase
no_clue       No clue supervision in either phase
no_agentic    No agentic confidence module (confidence scores fall back to margin)

Usage
-----
# Run all variants on a single backbone
python run_ablation.py --backbone_name convnext_base

# Run a specific variant only
python run_ablation.py --backbone_name convnext_base --variants full no_pretrain

# Quick smoke-test (1 epoch, small batch)
python run_ablation.py --backbone_name resnet50 --quick_test

Results land in:
  checkpoints/{backbone}/{variant}/pretrain/best.ckpt
  checkpoints/{backbone}/{variant}/finetune/best.ckpt
  checkpoints/{backbone}/{variant}/calibrate/best.ckpt
================================================================================
"""

import argparse
import subprocess
import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_SCRIPT = os.path.join(BASE_DIR, "train_multitask.py")

# ---------------------------------------------------------------------------
# Ablation configurations
# Each entry defines the parameter overrides relative to the full model.
# Keys map directly to train_multitask.py CLI arguments.
# ---------------------------------------------------------------------------
ABLATION_VARIANTS = {
    "full": {
        "description": "Complete ARCC — all components enabled",
        "pretrain_overrides":  {"lambda_clue": 2.0, "lambda_chaos": 1.0, "lambda_align": 0.3},
        "finetune_overrides":  {"lambda_diag": 2.0, "lambda_clue": 0.1, "lambda_chaos": 0.1, "lambda_align": 0.0},
        "skip_pretrain": False,
        "use_agentic_aux": True,
    },
    "no_pretrain": {
        "description": "No Phase 1 — Phase 2 initialised from ImageNet weights only",
        "pretrain_overrides":  {},
        "finetune_overrides":  {"lambda_diag": 2.0, "lambda_clue": 0.1, "lambda_chaos": 0.1, "lambda_align": 0.0},
        "skip_pretrain": True,
        "use_agentic_aux": True,
    },
    "no_spatial": {
        "description": "No spatial mask supervision (lambda_align=0 in Phase 1)",
        "pretrain_overrides":  {"lambda_clue": 2.0, "lambda_chaos": 1.0, "lambda_align": 0.0},
        "finetune_overrides":  {"lambda_diag": 2.0, "lambda_clue": 0.1, "lambda_chaos": 0.1, "lambda_align": 0.0},
        "skip_pretrain": False,
        "use_agentic_aux": True,
    },
    "no_chaos": {
        "description": "No chaos supervision in either phase",
        "pretrain_overrides":  {"lambda_clue": 2.0, "lambda_chaos": 0.0, "lambda_align": 0.3},
        "finetune_overrides":  {"lambda_diag": 2.0, "lambda_clue": 0.1, "lambda_chaos": 0.0, "lambda_align": 0.0},
        "skip_pretrain": False,
        "use_agentic_aux": True,
    },
    "no_clue": {
        "description": "No clue supervision in either phase",
        "pretrain_overrides":  {"lambda_clue": 0.0, "lambda_chaos": 1.0, "lambda_align": 0.0},
        "finetune_overrides":  {"lambda_diag": 2.0, "lambda_clue": 0.0, "lambda_chaos": 0.1, "lambda_align": 0.0},
        "skip_pretrain": False,
        "use_agentic_aux": True,
    },
    "no_agentic": {
        "description": "No agentic confidence module (confidence falls back to prediction margin)",
        "pretrain_overrides":  {"lambda_clue": 2.0, "lambda_chaos": 1.0, "lambda_align": 0.3},
        "finetune_overrides":  {"lambda_diag": 2.0, "lambda_clue": 0.1, "lambda_chaos": 0.1, "lambda_align": 0.0},
        "skip_pretrain": False,
        "use_agentic_aux": False,
    },
}


def build_base_args(args, phase, overrides, variant):
    """Return the CLI argument list for a single training phase."""
    cmd = [
        sys.executable, TRAIN_SCRIPT,
        "--phase", phase,
        "--backbone_name", args.backbone_name,
        "--ablation", variant,
        "--max_epochs", str(args.max_epochs),
        "--batch_size", str(args.batch_size),
        "--learning_rate", str(args.learning_rate),
        "--weight_decay", str(args.weight_decay),
        "--crop_size", str(args.crop_size),
        "--seed", str(args.seed),
        "--logger", args.logger,
        "--use_weighted_sampler",
        "--no_stop_grad_chaos",
    ]
    for key, val in overrides.items():
        cmd += [f"--{key}", str(val)]
    if args.quick_test:
        cmd.append("--quick_test")
    return cmd


def run_variant(variant_name, config, args):
    print("\n" + "=" * 80)
    print(f"ABLATION  ·  variant: {variant_name}")
    print(f"            {config['description']}")
    print("=" * 80)

    pretrain_ckpt = None

    # ── Phase 1: pretrain ────────────────────────────────────────────────────
    if not config["skip_pretrain"]:
        cmd = build_base_args(args, "pretrain", config["pretrain_overrides"], variant_name)
        if config["use_agentic_aux"]:
            cmd.append("--use_agentic_aux")
        print(f"\n[Phase 1] Command: {' '.join(cmd)}\n")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"[{variant_name}] Phase 1 failed with exit code {result.returncode}. Skipping variant.")
            return

        pretrain_ckpt = os.path.join(
            BASE_DIR, "checkpoints", args.backbone_name, variant_name, "pretrain", "best.ckpt",
        )
        if not os.path.exists(pretrain_ckpt):
            print(f"[{variant_name}] WARNING: Phase 1 checkpoint not found at {pretrain_ckpt}. "
                  "Phase 2 will start from ImageNet weights.")
            pretrain_ckpt = None
    else:
        print(f"\n[Phase 1] Skipped — {variant_name} uses ImageNet initialisation for Phase 2.")

    # ── Phase 2: finetune ────────────────────────────────────────────────────
    cmd = build_base_args(args, "finetune", config["finetune_overrides"], variant_name)
    if config["use_agentic_aux"]:
        cmd.append("--use_agentic_aux")
    if pretrain_ckpt:
        cmd += ["--phase1_ckpt", pretrain_ckpt]
    print(f"\n[Phase 2] Command: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[{variant_name}] Phase 2 failed with exit code {result.returncode}. Skipping calibration.")
        return

    # ── Phase 3: calibrate ───────────────────────────────────────────────────
    if config["use_agentic_aux"]:
        finetune_ckpt = os.path.join(
            BASE_DIR, "checkpoints", args.backbone_name, variant_name, "finetune", "best.ckpt",
        )
        if not os.path.exists(finetune_ckpt):
            print(f"[{variant_name}] WARNING: Phase 2 checkpoint not found at {finetune_ckpt}. Skipping calibration.")
            return

        cmd = build_base_args(args, "calibrate", {}, variant_name)
        cmd += ["--use_agentic_aux", "--phase2_ckpt", finetune_ckpt]
        cmd += ["--max_epochs", str(args.calibrate_epochs)]
        print(f"\n[Phase 3] Command: {' '.join(cmd)}\n")
        subprocess.run(cmd)
    else:
        print(f"\n[Phase 3] Skipped — {variant_name} has no agentic module to calibrate.")

    print(f"\n[{variant_name}] Done.")


def main():
    parser = argparse.ArgumentParser(description="Run ARCC ablation study")
    parser.add_argument("--backbone_name", type=str, default="convnext_base",
                        help="Backbone to use for all ablation variants")
    parser.add_argument("--variants", nargs="+", default=list(ABLATION_VARIANTS.keys()),
                        choices=list(ABLATION_VARIANTS.keys()),
                        help="Which ablation variants to run (default: all)")
    parser.add_argument("--max_epochs",      type=int,   default=100)
    parser.add_argument("--calibrate_epochs",type=int,   default=30)
    parser.add_argument("--batch_size",      type=int,   default=16)
    parser.add_argument("--learning_rate",   type=float, default=1e-4)
    parser.add_argument("--weight_decay",    type=float, default=1e-4)
    parser.add_argument("--crop_size",       type=int,   default=224)
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--logger",          type=str,   default="csv",
                        choices=["csv", "wandb"],
                        help="Use csv to keep ablation runs out of the sweep W&B project")
    parser.add_argument("--quick_test", action="store_true",
                        help="1 epoch, small batch — smoke test only")
    args = parser.parse_args()

    print(f"Backbone:  {args.backbone_name}")
    print(f"Variants:  {', '.join(args.variants)}")
    print(f"Max epochs (train): {args.max_epochs}  |  calibrate: {args.calibrate_epochs}")

    for variant_name in args.variants:
        run_variant(variant_name, ABLATION_VARIANTS[variant_name], args)

    print("\n" + "=" * 80)
    print("All ablation variants completed.")
    print(f"Results in: checkpoints/{args.backbone_name}/{{variant}}/finetune/best.ckpt")
    print("=" * 80)


if __name__ == "__main__":
    main()
