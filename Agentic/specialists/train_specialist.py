"""
Train one binary specialist.

Architecture (README §6.4 + user override):

  1. Backbone is auto-detected from a Phase 1 *or* Phase 2 multi-task
     checkpoint via ``checkpoint_inspect``. The user's recommendation is
     to start from Phase 1 (encoder pretrained on the chaos_and_clues
     corpus); pass that checkpoint via ``--init_ckpt``.
  2. By default the encoder is frozen and only the binary head is trained
     on the chaos_and_clues corpus (Option A / C in §6.4).
  3. Optionally fine-tune on the smaller Annotated_data train split for
     the target concept by passing ``--finetune_csv``. ``--unfreeze_all``
     enables full-model fine-tuning; otherwise only the head moves.
  4. Temperature is calibrated post-hoc on a held-out C&C val portion.

The trained specialist is saved under
``Agentic/specialists/checkpoints/<concept_safe>.ckpt``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import pytorch_lightning as pl
import torch

from ..perception.checkpoint_inspect import inspect_checkpoint
from .binary_specialist import BinarySpecialistModule, SpecialistConfig
from .dataset import build_loaders


# ----------------------------------------------------------------------
def _resolve_concept(name: str, kind: str) -> Tuple[str, int]:
    """Map a CLI ``--concept_name`` + ``--concept_kind`` to (kind, index)."""
    from CGCL.datasets.constants import CHAOS_LABELS, CLUES_NAMES
    if kind == "clue":
        names = list(CLUES_NAMES)
        if name in names:
            return "clue", names.index(name)
        try:
            return "clue", int(name)
        except ValueError:
            raise ValueError(f"unknown clue name {name!r}; choose from {names}")
    if kind == "chaos":
        names = list(CHAOS_LABELS)
        if name in names:
            return "chaos", names.index(name)
        try:
            return "chaos", int(name)
        except ValueError:
            raise ValueError(f"unknown chaos name {name!r}; choose from {names}")
    raise ValueError(f"unknown concept_kind {kind!r}")


def _safe(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_")


# ----------------------------------------------------------------------
def _split_train_val(csv_path: Path, val_frac: float, seed: int) -> Tuple[Path, Path]:
    """
    Carve a val portion out of the C&C corpus CSV. The C&C ``train.csv``
    is one flat list, so we hash-split deterministically by row to avoid
    overlap between train and val. Returns (train_path, val_path).
    """
    df = pd.read_csv(csv_path)
    rng = pd.Series(range(len(df))).sample(frac=1.0, random_state=seed).to_numpy()
    n_val = int(round(len(df) * val_frac))
    val_idx, train_idx = rng[:n_val], rng[n_val:]
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df   = df.iloc[val_idx].reset_index(drop=True)
    tmp = csv_path.parent / f".specialist_split_{csv_path.stem}"
    tmp.mkdir(exist_ok=True)
    tp = tmp / f"train_seed{seed}.csv"
    vp = tmp / f"val_seed{seed}.csv"
    train_df.to_csv(tp, index=False)
    val_df.to_csv(vp, index=False)
    return tp, vp


# ----------------------------------------------------------------------
def _train_one_stage(
    module: BinarySpecialistModule,
    train_csv: Path, val_csv: Optional[Path],
    image_dir: Path, vector_dir: Path,
    concept_kind: str, concept_index: int,
    *,
    batch_size: int, num_workers: int, img_size: int,
    max_epochs: int, accelerator: str, devices: int,
    logger_dir: Path, name: str,
) -> BinarySpecialistModule:
    train_loader, val_loader, train_ds = build_loaders(
        train_csv, val_csv, image_dir, vector_dir,
        concept_kind, concept_index,
        batch_size=batch_size, num_workers=num_workers, img_size=img_size,
    )
    # pos_weight from observed imbalance.
    pos, neg = train_ds.pos_neg_counts()
    if pos > 0 and neg > 0:
        module.pos_weight.fill_(min(neg / max(pos, 1), 20.0))
    print(f"[{name}] training rows={len(train_ds)}  pos={pos}  neg={neg}  "
          f"pos_weight={module.pos_weight.item():.2f}")

    trainer = pl.Trainer(
        max_epochs=max_epochs, accelerator=accelerator, devices=devices,
        default_root_dir=str(logger_dir),
        log_every_n_steps=10, num_sanity_val_steps=0,
    )
    trainer.fit(module, train_loader, val_loader)
    return module


# ----------------------------------------------------------------------
def train(
    concept_name:   str,
    concept_kind:   str,
    init_ckpt:      Path,
    cc_train_csv:   Path,
    cc_image_dir:   Path,
    cc_vector_dir:  Path,
    *,
    finetune_csv:   Optional[Path] = None,
    finetune_image_dir:  Optional[Path] = None,
    finetune_vector_dir: Optional[Path] = None,
    out_dir:        Path = Path("Agentic/specialists/checkpoints"),
    val_frac:       float = 0.15,
    batch_size:     int   = 16,
    num_workers:    int   = 2,
    max_epochs:     int   = 30,
    finetune_epochs:int   = 10,
    accelerator:    str   = "auto",
    devices:        int   = 1,
    unfreeze_all:   bool  = False,
    seed:           int   = 42,
) -> Path:
    pl.seed_everything(seed)
    kind, index = _resolve_concept(concept_name, concept_kind)

    # 1. Inspect the init checkpoint and build a matching specialist.
    src_cfg = inspect_checkpoint(init_ckpt)
    for w in src_cfg.warnings:
        print(f"[train_specialist] {w}")
    cfg = SpecialistConfig(
        concept_name=concept_name, concept_kind=kind,
        backbone_name=src_cfg.backbone_name,
        out_indices=tuple(src_cfg.out_indices),
        img_size=src_cfg.img_size,
    )
    module = BinarySpecialistModule(
        cfg, phase1_ckpt=init_ckpt, freeze_encoder=True,
    )

    # 2. Train head on the C&C corpus.
    train_csv, val_csv = _split_train_val(cc_train_csv, val_frac=val_frac, seed=seed)
    logger_dir = out_dir / f"_logs/{_safe(concept_name)}"
    logger_dir.mkdir(parents=True, exist_ok=True)
    module = _train_one_stage(
        module, train_csv, val_csv, cc_image_dir, cc_vector_dir,
        kind, index,
        batch_size=batch_size, num_workers=num_workers, img_size=src_cfg.img_size,
        max_epochs=max_epochs, accelerator=accelerator, devices=devices,
        logger_dir=logger_dir, name=f"{concept_name}/cc",
    )

    # 3. Optional fine-tune on Annotated_data for the same concept.
    if finetune_csv is not None:
        if unfreeze_all:
            for p in module.model.encoder.parameters():
                p.requires_grad = True
        module = _train_one_stage(
            module, finetune_csv, None,
            finetune_image_dir or cc_image_dir,
            finetune_vector_dir or cc_vector_dir,
            kind, index,
            batch_size=batch_size, num_workers=num_workers, img_size=src_cfg.img_size,
            max_epochs=finetune_epochs, accelerator=accelerator, devices=devices,
            logger_dir=logger_dir, name=f"{concept_name}/finetune",
        )

    # 4. Calibrate the temperature on the held-out C&C val split.
    _, val_loader, _ = build_loaders(
        cc_train_csv, val_csv, cc_image_dir, cc_vector_dir, kind, index,
        batch_size=batch_size, num_workers=num_workers, img_size=src_cfg.img_size,
    )
    if val_loader is not None:
        T = module.calibrate_temperature(val_loader)
        print(f"[{concept_name}] calibrated temperature T={T:.3f}")

    # 5. Save.
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{_safe(concept_name)}.ckpt"
    torch.save({
        "state_dict": module.state_dict(),
        "specialist_config": cfg.__dict__,
        "hyper_parameters": dict(module.hparams),
    }, out_path)
    print(f"[{concept_name}] saved -> {out_path}")
    return out_path


# ----------------------------------------------------------------------
def _cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--concept_name",   required=True,
                        help="One of the 9 CLUES_NAMES or 2 CHAOS_LABELS (or an integer index)")
    parser.add_argument("--concept_kind",   required=True, choices=["clue", "chaos"])
    parser.add_argument("--init_ckpt",      required=True, type=Path,
                        help="Phase 1 multi-task checkpoint to init the encoder from")
    parser.add_argument("--cc_train_csv",   required=True, type=Path)
    parser.add_argument("--cc_image_dir",   required=True, type=Path)
    parser.add_argument("--cc_vector_dir",  required=True, type=Path)

    parser.add_argument("--finetune_csv",        type=Path, default=None,
                        help="Annotated_data CSV to optionally fine-tune on")
    parser.add_argument("--finetune_image_dir",  type=Path, default=None)
    parser.add_argument("--finetune_vector_dir", type=Path, default=None)
    parser.add_argument("--unfreeze_all", action="store_true",
                        help="Unfreeze encoder during fine-tune (default: head only)")

    parser.add_argument("--out_dir",        type=Path, default=Path("Agentic/specialists/checkpoints"))
    parser.add_argument("--val_frac",       type=float, default=0.15)
    parser.add_argument("--batch_size",     type=int,   default=16)
    parser.add_argument("--num_workers",    type=int,   default=2)
    parser.add_argument("--max_epochs",     type=int,   default=30)
    parser.add_argument("--finetune_epochs",type=int,   default=10)
    parser.add_argument("--accelerator",    default="auto")
    parser.add_argument("--devices",        type=int,   default=1)
    parser.add_argument("--seed",           type=int,   default=42)
    args = parser.parse_args(argv)

    train(
        concept_name=args.concept_name, concept_kind=args.concept_kind,
        init_ckpt=args.init_ckpt,
        cc_train_csv=args.cc_train_csv, cc_image_dir=args.cc_image_dir,
        cc_vector_dir=args.cc_vector_dir,
        finetune_csv=args.finetune_csv,
        finetune_image_dir=args.finetune_image_dir,
        finetune_vector_dir=args.finetune_vector_dir,
        out_dir=args.out_dir, val_frac=args.val_frac,
        batch_size=args.batch_size, num_workers=args.num_workers,
        max_epochs=args.max_epochs, finetune_epochs=args.finetune_epochs,
        accelerator=args.accelerator, devices=args.devices,
        unfreeze_all=args.unfreeze_all, seed=args.seed,
    )


if __name__ == "__main__":
    _cli()
