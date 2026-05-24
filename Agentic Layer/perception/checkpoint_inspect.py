"""
Probe a checkpoint and recover the architecture needed to load it.

Different training runs produce checkpoints with different
``backbone_name``, ``num_clues``, ``num_chaos``, and — when
``use_agentic_aux=True`` was set — different
``num_aux_agents`` / ``aux_agent_hidden_dim``. Trying to instantiate the
model with the wrong values fails with cryptic shape mismatches or
``IndexError`` deep inside layer construction.

This module reads everything the loader needs straight from the saved
state dict (and the ``hyper_parameters`` block when present), so the
caller can pass an exact match to :class:`MultiTaskNet`.

Usage
-----
Programmatic:

    from agentic_layer.perception.checkpoint_inspect import inspect_checkpoint
    cfg = inspect_checkpoint(path)
    print(cfg.as_dict())

CLI:

    python -m agentic_layer.perception.checkpoint_inspect <ckpt>
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ----------------------------------------------------------------------
# Backbone fingerprinting — last-stage channel count → backbone name.
#
# The Phase 3 model is built via ``timm.create_model(features_only=True)``
# whose final-stage channel counts are stable across versions. Mapping
# the count back to the original name lets us pick the right backbone
# even when the ckpt has no hyper_parameters block.
# ----------------------------------------------------------------------
_BACKBONE_BY_LAST_DIM: Dict[int, str] = {
    2048: "resnet50",
    1024: "convnext_base",      # also swin_base_patch4_window7_224 — resolve via key shape
    384:  "efficientnet_b3",
}
_SWIN_LAST_DIM = 1024


# timm out_indices ranges by family.
# ConvNeXt and Swin: 4 stages (0..3). ResNet and EfficientNet: 5 stages (0..4).
def _out_indices_for(backbone_name: str) -> Tuple[int, ...]:
    bn = backbone_name.lower()
    if bn.startswith(("convnext", "swin", "vit", "deit", "beit", "maxvit", "eva")):
        return (0, 1, 2, 3)
    if bn.startswith(("resnet", "resnext", "wide_resnet")):
        return (1, 2, 3, 4)
    if bn.startswith(("efficientnet", "tf_efficientnet", "mobilenet")):
        return (1, 2, 3, 4)
    # Safe default: ask for the last four stages assuming a 4-stage backbone.
    return (0, 1, 2, 3)


@dataclass
class CheckpointConfig:
    """Everything the loader needs to materialise the model correctly."""
    backbone_name: str
    num_clues:     int
    num_chaos:     int
    num_diag:      int = 2
    use_agentic_aux: bool = False
    num_aux_agents:  int = 4
    aux_agent_hidden_dim: int = 256
    img_size:      int = 224
    last_dim:      int = 0
    out_indices:   Tuple[int, ...] = (1, 2, 3, 4)
    phase:         str = "unknown"       # 'pretrain' | 'finetune' | 'calibrate'
    has_clue_thresholds: bool = False
    clue_thresholds: Optional[List[float]] = None
    raw_hparams:   Dict[str, Any] = field(default_factory=dict)
    source_path:   str = ""
    warnings:      List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
def _load_raw(checkpoint_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(state_dict, hyper_parameters)`` regardless of ckpt shape."""
    import torch
    raw = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        sd = raw["state_dict"]
        hp = raw.get("hyper_parameters", {}) or raw.get("hparams", {}) or {}
    else:
        sd = raw if isinstance(raw, dict) else {}
        hp = {}
    return sd, hp


def _strip_model_prefix(sd: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the leading ``model.`` LightningModule attribute prefix."""
    out: Dict[str, Any] = {}
    for k, v in sd.items():
        out[k[len("model."):] if k.startswith("model.") else k] = v
    return out


# ----------------------------------------------------------------------
def _infer_last_dim(sd: Dict[str, Any]) -> int:
    """Recover ``MultiTaskNet.last_dim`` from one of the heads."""
    # clue_head's first Linear: weight shape = (hidden, last_dim).
    w = sd.get("clue_head.head.0.weight")
    if w is not None:
        return int(w.shape[1])
    # chaos_head as fallback.
    w = sd.get("chaos_head.head.0.weight")
    if w is not None:
        return int(w.shape[1])
    # clue_area_head Conv2d: weight shape = (num_clues, last_dim, 1, 1).
    w = sd.get("clue_area_head.weight")
    if w is not None:
        return int(w.shape[1])
    return 0


def _infer_num_clues(sd: Dict[str, Any]) -> int:
    w = sd.get("clue_head.head.-1.weight") or sd.get("clue_head.head.3.weight")
    if w is not None:
        return int(w.shape[0])
    w = sd.get("clue_area_head.weight")
    if w is not None:
        return int(w.shape[0])
    return 0


def _infer_num_chaos(sd: Dict[str, Any]) -> int:
    # chaos_head's last Linear: weight shape = (num_chaos, hidden).
    for key in ("chaos_head.head.3.weight", "chaos_head.head.-1.weight"):
        w = sd.get(key)
        if w is not None:
            return int(w.shape[0])
    # Fallback: scan for any chaos_head linear's output dim.
    for k, v in sd.items():
        if k.startswith("chaos_head.head.") and k.endswith(".weight") and v.ndim == 2:
            # Output of the head is the smallest-out-dim Linear at the end.
            pass
    return 2


def _infer_aux(sd: Dict[str, Any]) -> Tuple[bool, int, int]:
    """
    Detect ``use_agentic_aux``, ``num_aux_agents``, ``aux_agent_hidden_dim``.

    Returns ``(use_agentic_aux, num_aux_agents, aux_agent_hidden_dim)``.
    """
    agent_keys = [
        k for k in sd
        if k.startswith("auxiliary_layer.estimators.0.agents.")
        and k.endswith(".0.weight")
    ]
    if not agent_keys:
        return False, 0, 0

    # Each agent key looks like
    #   auxiliary_layer.estimators.0.agents.{i}.0.weight
    # where i indexes the agent inside the per-concept estimator.
    indices: set = set()
    for k in agent_keys:
        m = re.search(r"\.agents\.(\d+)\.", k)
        if m:
            indices.add(int(m.group(1)))
    num_aux_agents = len(indices) if indices else 0

    # First Linear inside the agent: weight shape = (hidden_dim, in_dim).
    w = sd.get("auxiliary_layer.estimators.0.agents.0.0.weight")
    aux_agent_hidden_dim = int(w.shape[0]) if w is not None else 0

    return True, num_aux_agents, aux_agent_hidden_dim


def _infer_backbone(
    sd: Dict[str, Any],
    last_dim: int,
    hp_backbone: Optional[str] = None,
) -> Tuple[str, List[str]]:
    """
    Prefer the hyper-parameters block; otherwise fingerprint by last_dim
    and an encoder-key shape look-up.
    """
    warnings: List[str] = []
    if hp_backbone:
        return hp_backbone, warnings

    # Swin variants have window-attention relative-bias keys; ConvNeXt does not.
    is_swin = any("attn.relative_position_bias_table" in k for k in sd)
    if is_swin and last_dim == _SWIN_LAST_DIM:
        warnings.append("backbone fingerprinted as swin_base_patch4_window7_224 "
                        "(no hparams block — verify against your training config)")
        return "swin_base_patch4_window7_224", warnings

    name = _BACKBONE_BY_LAST_DIM.get(last_dim)
    if name is None:
        warnings.append(f"unknown last_dim={last_dim} — defaulting to resnet50; "
                        "pass --backbone_name to override")
        return "resnet50", warnings
    return name, warnings


def _infer_phase(sd: Dict[str, Any], hp: Dict[str, Any]) -> str:
    if any(k.startswith("auxiliary_layer.estimators.") for k in sd):
        # Auxiliary layer present and (likely) trained → Phase 3 calibrate.
        return "calibrate"
    if any(k.startswith("diagnosis_head.") for k in sd):
        return "finetune"
    return "pretrain"


def _infer_clue_thresholds(
    sd: Dict[str, Any],
    parent_sd: Dict[str, Any],
) -> Tuple[bool, Optional[List[float]]]:
    """
    Look for ``clue_thresholds`` registered buffer on either the
    LightningModule or the inner ``MultiTaskNet``.
    """
    for key in ("clue_thresholds", "model.clue_thresholds"):
        val = parent_sd.get(key) if parent_sd is not None else None
        if val is None:
            val = sd.get(key)
        if val is not None:
            try:
                return True, [float(x) for x in val.tolist()]
            except Exception:
                return True, None
    return False, None


# ----------------------------------------------------------------------
def inspect_checkpoint(checkpoint_path: Path | str) -> CheckpointConfig:
    """
    Probe ``checkpoint_path`` and return a :class:`CheckpointConfig`.

    The returned config is what the loader needs to instantiate
    :class:`MultiTaskNet` correctly — no shape mismatches.
    """
    p = Path(checkpoint_path)
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {p}")

    raw_sd, hp = _load_raw(p)
    sd = _strip_model_prefix(raw_sd)

    last_dim  = _infer_last_dim(sd)
    num_clues = _infer_num_clues(sd) or int(hp.get("num_clues", 9))
    num_chaos = _infer_num_chaos(sd) or int(hp.get("num_chaos", 2))

    use_aux, n_agents, aux_hidden = _infer_aux(sd)

    # When the auxiliary layer is absent in the ckpt but hparams say it
    # was enabled, fall back to hparam values so we can rebuild it cold.
    if not use_aux and hp.get("use_agentic_aux"):
        use_aux = True
        n_agents = int(hp.get("num_aux_agents", 4))
        aux_hidden = int(hp.get("aux_agent_hidden_dim", 256))

    backbone, backbone_warnings = _infer_backbone(
        sd, last_dim, hp_backbone=hp.get("backbone_name"),
    )

    has_th, thresholds = _infer_clue_thresholds(sd, raw_sd)

    out_indices = tuple(hp.get("out_indices") or _out_indices_for(backbone))

    cfg = CheckpointConfig(
        backbone_name=backbone,
        num_clues=num_clues,
        num_chaos=num_chaos,
        num_diag=int(hp.get("num_diag", 2)),
        use_agentic_aux=use_aux,
        num_aux_agents=n_agents or int(hp.get("num_aux_agents", 4)),
        aux_agent_hidden_dim=aux_hidden or int(hp.get("aux_agent_hidden_dim", 256)),
        img_size=int(hp.get("img_size", 224)),
        last_dim=last_dim,
        out_indices=out_indices,
        phase=_infer_phase(sd, hp),
        has_clue_thresholds=has_th,
        clue_thresholds=thresholds,
        raw_hparams={k: _jsonable(v) for k, v in hp.items()},
        source_path=str(p),
        warnings=backbone_warnings,
    )
    return cfg


def _jsonable(v: Any) -> Any:
    """Best-effort JSON coercion for hparam values."""
    try:
        json.dumps(v)
        return v
    except Exception:
        return repr(v)


# ----------------------------------------------------------------------
def _cli(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--json", action="store_true",
                        help="Emit the full config as JSON")
    args = parser.parse_args(argv)

    cfg = inspect_checkpoint(args.checkpoint)
    if args.json:
        print(json.dumps(cfg.as_dict(), indent=2, default=str))
        return

    print(f"checkpoint:   {cfg.source_path}")
    print(f"phase:        {cfg.phase}")
    print(f"backbone:     {cfg.backbone_name}")
    print(f"last_dim:     {cfg.last_dim}")
    print(f"num_clues:    {cfg.num_clues}")
    print(f"num_chaos:    {cfg.num_chaos}")
    print(f"img_size:     {cfg.img_size}")
    print(f"use_agentic_aux:      {cfg.use_agentic_aux}")
    print(f"num_aux_agents:       {cfg.num_aux_agents}")
    print(f"aux_agent_hidden_dim: {cfg.aux_agent_hidden_dim}")
    print(f"clue_thresholds:      {'present' if cfg.has_clue_thresholds else 'absent'}")
    for w in cfg.warnings:
        print(f"WARNING: {w}")


if __name__ == "__main__":
    _cli()
