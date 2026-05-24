# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-task deep learning framework for skin cancer diagnosis on the ISIC-2019 dataset. The model predicts:
- **Diagnosis**: MEL (melanoma, malignant) vs. NV (melanocytic nevus, benign) — binary (Phase 2 only)
- **9 dermoscopic clues**: Spatial activation maps (H×W) + global presence (binary multi-label)
- **2 chaos indicators**: `structure_is_chaotic` and `colour_is_chaotic` — binary each
- **Per-concept confidence scores**: One score per clue/chaos concept, from `PerConceptAuxiliaryHub` (optional)

Training runs from `CGCL/`. Three phases: pretrain → finetune → calibrate.

## Setup

```bash
pip install torch torchvision  # Install CUDA build first if needed
pip install -r requirements.txt
```

Set `WANDB_API_KEY` in `CGCL/.env` for experiment logging (or use `--logger csv` to skip W&B).

## Training Commands

All commands run from `CGCL/`:

```bash
# Phase 1 — pretrain (clue + chaos + spatial alignment, no diagnosis)
python train_multitask.py --phase pretrain --max_epochs 100 --batch_size 16 \
  --backbone_name convnext_base --lambda_align 0.5

# Phase 2 — finetune from pretrain checkpoint
python train_multitask.py --phase finetune --backbone_name convnext_base \
  --lambda_diag 2.0 --task_mode multitask \
  --phase1_ckpt checkpoints/pretrain/convnext_base/best.ckpt

# Phase 3 — calibrate auxiliary confidence layer only (backbone + heads frozen)
python train_multitask.py --phase calibrate --backbone_name convnext_base \
  --phase2_ckpt checkpoints/finetune/convnext_base/best.ckpt

# Run Phase 1 + Phase 2 sequentially
python train_multitask.py --phase all --max_epochs 100 --batch_size 16

# Diagnosis-only ablation (no clue/chaos auxiliary tasks)
python train_multitask.py --phase finetune --task_mode diag_only

# Quick smoke test
python train_multitask.py --phase pretrain --max_epochs 1 --batch_size 8 --quick_test
```

Key arguments:
- `--backbone_name`: `resnet50` (default), `convnext_base`, `efficientnet_b3`, `swin_base_patch4_window7_224`
- `--task_mode`: `multitask` (default) | `diag_only`
- `--use_agentic_aux`: enable `PerConceptAuxiliaryHub` (off by default)
- `--num_aux_agents`: number of specialist networks per concept (default 4)
- `--logger`: `wandb` (default) | `csv`
- `--lambda_diag/clue/chaos/align/confidence`: loss weights for each objective

## Hyperparameter Sweep

```bash
wandb sweep sweep.yaml
wandb agent <sweep-id>
```

## Architecture

**Three training modules** defined in `CGCL/models/cgcl/multitask_module.py`:
- `PretrainModule` — Phase 1
- `FinetuneModule` — Phase 2
- `AuxiliaryCalibrationModule` — Phase 3

### MultiTaskNet (`multitask_module.py:109`)

```
Input (3, 224, 224)
  → CNN backbone (timm, feature_pyramid mode)
  → last_feat [B, C, h, w]
  → global_pool → pooled [B, C]

  ┌─ clue_area_head (Conv2d 1×1 → upsample) → area_logits [B, K, H, W]
  │    → GAP → clue_area_pooled [B, K]
  │
  ├─ clue_head (GlobalMLPHead) → clue_logits = clue_head(pooled) + clue_area_pooled  [B, K]
  │
  ├─ chaos_head (GlobalMLPHead) → chaos_logits [B, 2]
  │
  ├─ auxiliary_layer (PerConceptAuxiliaryHub, optional)
  │    → clue_confidence [B, K], chaos_confidence [B, 2]
  │    (fallback when disabled: max(p, 1−p) from sigmoid logits)
  │
  └─ diagnosis_head (GlobalMLPHead, Phase 2 only)*
       input: cat([pooled, clue_area_pooled, stop_grad(chaos_logits)])  dim = C+K+2
       → diagnosis_logits [B, 2]
```

*`_run_diagnosis_head = False` in Phase 1; set to `True` by `FinetuneModule`.

### Agentic Confidence Components

**`ConceptConfidenceEstimator`** (`multitask_module.py:37`) — one per concept:
- `router`: Linear → LayerNorm → Linear → softmax → weights `[B, E]`
- `agents`: `E` independent specialist MLPs (Linear → ReLU → Dropout → Linear → Sigmoid) → scores `[B, E]`
- output: `(weights * scores).sum(dim=-1)` → scalar confidence in `[0, 1]`

**`PerConceptAuxiliaryHub`** (`multitask_module.py:72`) — owns one `ConceptConfidenceEstimator` per clue/chaos concept (T = K + 2 = 11 total). Runs in parallel with main heads; never modifies logits.

### Loss Functions

| Loss | Formula | Active phases |
|------|---------|---------------|
| Clue presence (`L_clue`) | Multi-label BCE with per-clue `pos_weight = min(N⁻/N⁺, w_max)` | 1, 2 |
| Spatial alignment (`L_align`) | Per-pixel BCE on `area_logits` vs ground-truth masks | 1, 2 |
| Chaos (`L_chaos`) | BCE on structural + colour chaos independently | 1, 2 |
| Confidence (`L_conf`) | MSE(s_t, s*_t) where s*_t = p_correct given ground truth | 1, 2, 3 |
| Diagnosis (`L_diag`) | Cross-entropy with label smoothing ε=0.1 | 2 |

**Phase 1**: `L = λ_clue·L_clue + λ_chaos·L_chaos + λ_align·L_align [+ λ_s·L_conf]`  
**Phase 2**: `L = λ_diag·L_diag + λ_clue·L_clue + λ_chaos·L_chaos + λ_align·L_align [+ λ_s·L_conf]`  
**Phase 3**: `L = L_conf` (all other parameters frozen)

Default weights: `λ_diag=2.0`, `λ_clue=0.1` (Phase 2), `λ_chaos=0.1` (Phase 2), `λ_align=0.5`, `λ_s=0.1`.

### Per-Clue Threshold Calibration

At end of each validation epoch (Phase 2), `FinetuneModule` grid-searches `τ ∈ {0.05, 0.10, …, 0.95}` per clue, selecting the threshold that maximises per-clue validation F1. Best thresholds are stored as registered buffers and used at test time.

### Confidence Metrics (logged when `use_agentic_aux=True`)

- **Brier score**: MSE(conf, binary correctness) — lower is better
- **Calibration gap**: |mean(conf) − accuracy| — lower is better
- **Separation**: `conf_when_correct` vs `conf_when_wrong` — higher gap is better

## Data

**Annotated dataset** (465 images) lives in `Annotated_data/`:
- `Images/` — 467 JPGs
- `GroundTruthMasks/` — 9-channel numpy masks (one per clue)
- `Vectors/` — 9-dim binary clue presence vectors
- `train.csv` / `val.csv` / `test.csv` — 325 / 70 / 70 split

**Dataset classes** (`CGCL/datasets/dataset.py`):
- `PretrainDataset` — returns `{imgs, clue_present, chaos_labels, clue_masks}` (no diagnosis)
- `FinetuneDataset` — adds `diagnosis_labels` (1 = MEL, 0 = NV)

**Transforms** (`CGCL/datasets/transforms.py`): `SpatialClueDataTransforms` applies synchronized augmentations to image + clue masks (random crop train, center crop val/test; normalize to `[-1, 1]`).

**Raw data preprocessing** is handled by `Dataprocess/preprocess.py` (XML parsing → masks + vectors → CSVs). Only needs rerunning if re-processing original annotations.

## Key Files

| File | Purpose |
|------|---------|
| `CGCL/train_multitask.py` | Entry point — CLI args, phase orchestration, trainer setup |
| `CGCL/models/cgcl/multitask_module.py` | `MultiTaskNet`, `PretrainModule`, `FinetuneModule`, `AuxiliaryCalibrationModule` |
| `CGCL/datasets/dataset.py` | `PretrainDataset`, `FinetuneDataset`, `BaseDataset` |
| `CGCL/datasets/transforms.py` | `SpatialClueDataTransforms` — synced image+mask augmentation |
| `CGCL/datasets/constants.py` | `CLUES_NAMES`, `CHAOS_LABELS`, `DIAGNOSIS_LABELS` |
| `CGCL/datasets/datamodule.py` | PyTorch Lightning `DataModule` |
| `CGCL/callbacks/agent_controller.py` | Agentic routing callbacks |
| `Dataprocess/preprocess.py` | One-time annotation preprocessing |
| `sweep.yaml` | W&B Bayesian hyperparameter sweep config |
