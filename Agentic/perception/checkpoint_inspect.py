"""
Probe a perception checkpoint and recover the architecture needed to
load it. Different training runs produce checkpoints with different
backbones, ``out_indices``, ``num_aux_agents`` / ``aux_agent_hidden_dim``;
this inspector reads everything the loader needs straight from the saved
state dict, so the caller passes an exact match to :class:`MultiTaskNet`.

CLI::

    python -m Agentic.perception.checkpoint_inspect <ckpt> [--json] [--debug]

The resolver detects the backbone family from distinctive ``encoder.*``
state-dict keys and then probes ``timm.create_model(features_only=True)``
candidates within that family until the constructed feature stage's
channel count matches the value recovered from clue_head's weight. This
handles checkpoints saved with arbitrary ``out_indices`` and the
``features_only`` wrapper differences across timm families
(ConvNeXt/Swin use ``flatten_sequential``, ViT/DeiT3 wrap inside an extra
``model.`` attribute, etc.).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ----------------------------------------------------------------------
# Backbone resolution
# ----------------------------------------------------------------------
_FAMILY_CANDIDATES: Dict[str, List[str]] = {
    "convnext": [
        "convnext_tiny", "convnext_small", "convnext_base",
        "convnext_large", "convnextv2_base", "convnextv2_large",
    ],
    "swin": [
        "swin_tiny_patch4_window7_224", "swin_small_patch4_window7_224",
        "swin_base_patch4_window7_224",  "swin_large_patch4_window7_224",
    ],
    "efficientnet": [
        "efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
        "efficientnet_b3", "efficientnet_b4", "efficientnet_b5",
        "tf_efficientnet_b0", "tf_efficientnet_b3",
    ],
    "resnet": [
        "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
        "resnext50_32x4d", "wide_resnet50_2",
    ],
    "vit": [
        "deit3_small_patch16_224", "deit3_base_patch16_224", "deit3_large_patch16_224",
        "deit_small_patch16_224",  "deit_base_patch16_224",
        "vit_small_patch16_224",   "vit_base_patch16_224",   "vit_large_patch16_224",
        "beit_base_patch16_224",   "beit_large_patch16_224",
        "eva02_base_patch14_224",
    ],
}

_OUT_INDICES_GRID: Dict[str, List[Tuple[int, ...]]] = {
    "convnext":     [(0, 1, 2, 3), (0, 0, 1, 2), (0, 1, 1, 2)],
    "swin":         [(0, 1, 2, 3), (0, 0, 1, 2)],
    "efficientnet": [(1, 2, 3, 4), (0, 1, 2, 3), (1, 2, 3, 3)],
    "resnet":       [(1, 2, 3, 4), (0, 1, 2, 3), (1, 2, 2, 3)],
    "vit":          [(0, 1, 2, 3)],
}

_STRIP_PREFIXES = ("module.", "model.", "net.", "lightning_module.")


@dataclass
class CheckpointConfig:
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
    phase:         str = "unknown"
    has_clue_thresholds: bool = False
    clue_thresholds: Optional[List[float]] = None
    raw_hparams:   Dict[str, Any] = field(default_factory=dict)
    source_path:   str = ""
    warnings:      List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
def _load_raw(checkpoint_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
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
    """Strip common wrapper prefixes; loops to handle nested wraps."""
    out: Dict[str, Any] = {}
    for k, v in sd.items():
        new_k = k
        for _ in range(4):
            stripped = False
            for prefix in _STRIP_PREFIXES:
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix):]
                    stripped = True
                    break
            if not stripped:
                break
        out[new_k] = v
    return out


def _find_key(sd: Dict[str, Any], suffix: str) -> Optional[Any]:
    v = sd.get(suffix)
    if v is not None:
        return v
    for k, val in sd.items():
        if k.endswith(suffix):
            return val
    return None


# ----------------------------------------------------------------------
def _infer_num_clues(sd: Dict[str, Any]) -> int:
    for suffix in ("clue_head.head.3.weight", "clue_head.head.2.weight"):
        w = _find_key(sd, suffix)
        if w is not None and w.ndim == 2:
            return int(w.shape[0])
    w = _find_key(sd, "clue_area_head.weight")
    if w is not None:
        return int(w.shape[0])
    return 0


def _infer_num_chaos(sd: Dict[str, Any]) -> int:
    for suffix in ("chaos_head.head.3.weight", "chaos_head.head.2.weight"):
        w = _find_key(sd, suffix)
        if w is not None and w.ndim == 2:
            return int(w.shape[0])
    return 2


def _infer_last_dim(sd: Dict[str, Any], num_clues: int = 0, num_chaos: int = 0) -> int:
    w = _find_key(sd, "clue_head.head.0.weight")
    if w is not None:
        return int(w.shape[1])
    w = _find_key(sd, "chaos_head.head.0.weight")
    if w is not None:
        return int(w.shape[1])
    w = _find_key(sd, "clue_area_head.weight")
    if w is not None:
        return int(w.shape[1])
    w = _find_key(sd, "diagnosis_head.head.0.weight")
    if w is not None and num_clues > 0:
        return int(w.shape[1]) - num_clues - num_chaos
    return 0


def _infer_aux(sd: Dict[str, Any]) -> Tuple[bool, int, int]:
    agent_keys = [
        k for k in sd
        if "auxiliary_layer.estimators.0.agents." in k
        and k.endswith(".0.weight")
    ]
    if not agent_keys:
        return False, 0, 0

    indices: set = set()
    for k in agent_keys:
        m = re.search(r"\.agents\.(\d+)\.", k)
        if m:
            indices.add(int(m.group(1)))
    num_aux_agents = len(indices) if indices else 0

    w = _find_key(sd, "auxiliary_layer.estimators.0.agents.0.0.weight")
    aux_agent_hidden_dim = int(w.shape[0]) if w is not None else 0
    return True, num_aux_agents, aux_agent_hidden_dim


def _infer_phase(sd: Dict[str, Any], hp: Dict[str, Any]) -> str:
    if any("auxiliary_layer.estimators." in k for k in sd):
        return "calibrate"
    if any("diagnosis_head." in k for k in sd):
        return "finetune"
    return "pretrain"


def _infer_clue_thresholds(sd: Dict[str, Any], parent_sd: Dict[str, Any]) -> Tuple[bool, Optional[List[float]]]:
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
def _detect_family(sd: Dict[str, Any]) -> Optional[str]:
    """
    Substring-based family detection.

    timm wraps the encoder differently per family — ``features_only=True``
    runs ``flatten_sequential=True`` for some (ConvNeXt/Swin) which
    rewrites dots to underscores, and wraps ViT/DeiT3 inside an extra
    ``model.`` attribute. Looking for distinctive substrings anywhere in
    the key avoids every layout-specific edge case.
    """
    keys = list(sd.keys())

    def any_has(*tokens: str) -> bool:
        return any(all(tok in k for tok in tokens) for k in keys)

    if any_has("relative_position_bias_table") and any_has("patch_embed"):
        return "swin"
    if any_has("stem") and any_has("stages"):
        return "convnext"
    if any_has("conv_stem") and any_has("blocks"):
        return "efficientnet"
    if any_has("conv1") and any_has("layer1"):
        return "resnet"
    if any_has("cls_token") or any_has("pos_embed"):
        return "vit"
    if any_has("blocks.0.attn.qkv"):
        return "vit"
    return None


def _family_of(backbone_name: str) -> Optional[str]:
    bn = backbone_name.lower()
    for family in _FAMILY_CANDIDATES:
        if bn.startswith(family) or (family == "resnet" and bn.startswith(("resnext", "wide_resnet"))):
            return family
    return None


def _channels_match(backbone: str, out_indices: Sequence[int], last_dim: int, img_size: int) -> bool:
    try:
        import timm
        family = _family_of(backbone) or ""
        kwargs = dict(pretrained=False, features_only=True, out_indices=tuple(out_indices))
        if family in ("swin", "vit"):
            kwargs["img_size"] = img_size
        m = timm.create_model(backbone, **kwargs)
        ch = m.feature_info.channels()
        return bool(ch) and ch[-1] == last_dim
    except Exception:
        return False


def _restrict_vit_subfamily(sd: Dict[str, Any], family: str) -> Optional[List[str]]:
    """
    Within the ViT family, vit_base / deit3_base / beit_base all share
    last_dim=768. Pick the right subfamily from signature keys so the
    eventual load_state_dict does not fail on missing LayerScale /
    distillation / relative-position-index parameters.
    """
    if family != "vit":
        return None
    keys = list(sd.keys())
    def has(token: str) -> bool:
        return any(token in k for k in keys)
    if has("gamma_1") or has(".ls1.gamma"):
        return [c for c in _FAMILY_CANDIDATES["vit"] if c.startswith(("deit3", "eva02"))]
    if has("dist_token"):
        return [c for c in _FAMILY_CANDIDATES["vit"] if c.startswith("deit_")]
    if has("relative_position_index"):
        return [c for c in _FAMILY_CANDIDATES["vit"] if c.startswith("beit")]
    return [c for c in _FAMILY_CANDIDATES["vit"] if c.startswith("vit_")]


def _probe_timm_combination(
    family: str, last_dim: int, img_size: int,
    candidates: Optional[List[str]] = None,
) -> Optional[Tuple[str, Tuple[int, ...]]]:
    try:
        import timm  # noqa: F401
    except ImportError:
        return None
    candidates = candidates if candidates is not None else _FAMILY_CANDIDATES.get(family, [])
    grids = _OUT_INDICES_GRID.get(family, [(0, 1, 2, 3)])
    for backbone in candidates:
        for out_idx in grids:
            if _channels_match(backbone, out_idx, last_dim, img_size):
                return backbone, out_idx
    return None


def _resolve_backbone(
    sd: Dict[str, Any], last_dim: int, img_size: int,
    hp_backbone: Optional[str] = None,
    hp_out_indices: Optional[Sequence[int]] = None,
) -> Tuple[str, Tuple[int, ...], List[str]]:
    warnings: List[str] = []
    sd_family = _detect_family(sd)
    hp_family = _family_of(hp_backbone) if hp_backbone else None

    if hp_backbone and hp_family and sd_family and hp_family != sd_family:
        warnings.append(
            f"hparams say backbone={hp_backbone} (family={hp_family}) but "
            f"state-dict keys look like family={sd_family} — ignoring hparams"
        )
        hp_backbone = None
        hp_out_indices = None

    if hp_backbone and hp_out_indices is not None:
        if _channels_match(hp_backbone, tuple(hp_out_indices), last_dim, img_size):
            return hp_backbone, tuple(hp_out_indices), warnings
        warnings.append(
            f"hparams say backbone={hp_backbone} out_indices={tuple(hp_out_indices)} "
            f"but state-dict last_dim={last_dim} disagrees — probing alternatives"
        )

    if hp_backbone:
        family = _family_of(hp_backbone)
        if family:
            for out_idx in _OUT_INDICES_GRID.get(family, [(0, 1, 2, 3)]):
                if _channels_match(hp_backbone, out_idx, last_dim, img_size):
                    return hp_backbone, out_idx, warnings

    if sd_family:
        candidate_list = _restrict_vit_subfamily(sd, sd_family)
        hit = _probe_timm_combination(sd_family, last_dim, img_size, candidates=candidate_list)
        if hit:
            backbone, out_idx = hit
            warnings.append(
                f"resolved {backbone} out_indices={out_idx} from encoder keys "
                f"(no usable hparams) — confirm against your training config"
            )
            return backbone, out_idx, warnings

    warnings.append(
        f"could not resolve backbone for last_dim={last_dim}; "
        "defaulting to resnet50 (1,2,3,4). Pass --backbone_name explicitly."
    )
    return "resnet50", (1, 2, 3, 4), warnings


def _jsonable(v: Any) -> Any:
    try:
        json.dumps(v)
        return v
    except Exception:
        return repr(v)


# ----------------------------------------------------------------------
def inspect_checkpoint(checkpoint_path: Path | str) -> CheckpointConfig:
    p = Path(checkpoint_path)
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {p}")

    raw_sd, hp = _load_raw(p)
    sd = _strip_model_prefix(raw_sd)

    num_clues = _infer_num_clues(sd) or int(hp.get("num_clues", 9))
    num_chaos = _infer_num_chaos(sd) or int(hp.get("num_chaos", 2))
    last_dim  = _infer_last_dim(sd, num_clues=num_clues, num_chaos=num_chaos)

    use_aux, n_agents, aux_hidden = _infer_aux(sd)
    if not use_aux and hp.get("use_agentic_aux"):
        use_aux = True
        n_agents = int(hp.get("num_aux_agents", 4))
        aux_hidden = int(hp.get("aux_agent_hidden_dim", 256))

    img_size_hint = int(hp.get("img_size", 224))
    backbone, out_indices, warnings = _resolve_backbone(
        sd, last_dim, img_size=img_size_hint,
        hp_backbone=hp.get("backbone_name"),
        hp_out_indices=hp.get("out_indices"),
    )
    has_th, thresholds = _infer_clue_thresholds(sd, raw_sd)

    return CheckpointConfig(
        backbone_name=backbone,
        num_clues=num_clues, num_chaos=num_chaos,
        num_diag=int(hp.get("num_diag", 2)),
        use_agentic_aux=use_aux,
        num_aux_agents=n_agents or int(hp.get("num_aux_agents", 4)),
        aux_agent_hidden_dim=aux_hidden or int(hp.get("aux_agent_hidden_dim", 256)),
        img_size=img_size_hint, last_dim=last_dim, out_indices=out_indices,
        phase=_infer_phase(sd, hp),
        has_clue_thresholds=has_th, clue_thresholds=thresholds,
        raw_hparams={k: _jsonable(v) for k, v in hp.items()},
        source_path=str(p), warnings=warnings,
    )


# ----------------------------------------------------------------------
def _cli(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--json",  action="store_true")
    parser.add_argument("--debug", action="store_true",
                        help="Dump head/encoder state-dict keys + shapes")
    args = parser.parse_args(argv)

    if args.debug:
        raw_sd, hp = _load_raw(args.checkpoint)
        sd = _strip_model_prefix(raw_sd)
        print(f"=== {args.checkpoint} ===")
        print(f"top-level keys (first 5): {list(raw_sd)[:5]}")
        print(f"after prefix-strip (first 5): {list(sd)[:5]}")
        print(f"\nhyper_parameters:")
        for k, v in (hp or {}).items():
            print(f"  {k}: {v!r}")
        print(f"\nhead keys:")
        head_keys = sorted([k for k in sd if any(s in k for s in
            ("clue_head", "chaos_head", "diagnosis_head", "clue_area_head",
             "auxiliary_layer"))])
        for k in head_keys:
            tensor = sd[k]
            shape = tuple(tensor.shape) if hasattr(tensor, "shape") else "?"
            print(f"  {k:60s}  shape={shape}")
        print(f"\nencoder keys (first 12):")
        encoder_keys = sorted([k for k in sd if k.startswith("encoder")])
        for k in encoder_keys[:12]:
            print(f"  {k}")
        if len(encoder_keys) > 12:
            print(f"  ... ({len(encoder_keys) - 12} more)")
        print()

    cfg = inspect_checkpoint(args.checkpoint)
    if args.json:
        print(json.dumps(cfg.as_dict(), indent=2, default=str))
        return

    print(f"checkpoint:   {cfg.source_path}")
    print(f"phase:        {cfg.phase}")
    print(f"backbone:     {cfg.backbone_name}")
    print(f"out_indices:  {cfg.out_indices}")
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
