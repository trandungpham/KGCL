"""
Build the FAISS retrieval index over a labelled corpus.

Workflow
--------
1. Load the corpus CSV (train split only — test images must never enter).
2. Run :class:`perception.PerceptionModel` over each image to obtain the
   L2-normalised pooled embedding plus clue/chaos presence vectors and
   the binary diagnosis label.
3. Build an inner-product FAISS index (``IndexFlatIP`` by default; switch
   to ``IndexHNSWFlat`` automatically once N > 50k for tractability).
4. Persist three artefacts side-by-side:
     index/faiss.index
     index/sidecar.parquet      — case_id, label, clue_vec, chaos_vec, embedding
     index/manifest.json        — build provenance: model ckpt, source csv,
                                   row count, dim, sha256 hashes

The CLI runs the full build; the importable functions support unit tests
and notebook use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# perception is imported lazily so build_index.py can be inspected even
# in environments without torch.

DEFAULT_INDEX_PATH    = Path(__file__).parent / "index" / "faiss.index"
DEFAULT_SIDECAR_PATH  = Path(__file__).parent / "index" / "sidecar.parquet"
DEFAULT_MANIFEST_PATH = Path(__file__).parent / "index" / "manifest.json"


# ----------------------------------------------------------------------
@dataclass
class _CorpusRow:
    case_id: str
    label_idx: int                  # 0 = benign, 1 = malignant
    label_str: str
    clue_present: np.ndarray        # uint8 [K]
    chaos_present: np.ndarray       # uint8 [2]
    embedding: np.ndarray           # float32 [D], L2-normalised


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------
def encode_corpus(
    corpus_csv: Path,
    image_dir: Path,
    checkpoint: Path,
    backbone_name: Optional[str] = None,
    device: Optional[str] = None,
    img_size: Optional[int] = None,
    batch_size: int = 16,
    label_col: str = "binary_label",
    image_col: str = "image",
    image_ext: str = ".jpg",
) -> List[_CorpusRow]:
    """
    Run the perception model over every row of ``corpus_csv`` and return
    the rows annotated with embeddings and concept vectors.
    """
    from ..perception.inference import PerceptionModel
    from ..data.binary_label_map import to_binary_idx

    df = pd.read_csv(corpus_csv)
    if label_col not in df.columns:
        if "diagnosis" not in df.columns:
            raise ValueError(
                f"corpus CSV is missing both {label_col!r} and 'diagnosis' columns"
            )
        df[label_col] = df["diagnosis"].apply(
            lambda d: ("malignant" if to_binary_idx(d, strict=False) == 1 else "benign")
            if to_binary_idx(d, strict=False) is not None else None
        )
        df = df[df[label_col].notna()].reset_index(drop=True)

    model = PerceptionModel(
        checkpoint=checkpoint,
        backbone_name=backbone_name,
        device=device,
        img_size=img_size,
    )

    rows: List[_CorpusRow] = []
    images = df[image_col].astype(str).tolist()
    labels = df[label_col].astype(str).tolist()

    for batch_start in range(0, len(images), batch_size):
        batch_end = min(batch_start + batch_size, len(images))
        paths = [image_dir / f"{name}{image_ext}" for name in images[batch_start:batch_end]]
        valid = [(p, name, labels[batch_start + i])
                 for i, (p, name) in enumerate(zip(paths, images[batch_start:batch_end]))
                 if p.exists()]
        if not valid:
            continue
        records = model.predict_batch([p for p, _, _ in valid])
        for (path, name, label_str), rec in zip(valid, records):
            label_idx = 1 if label_str == "malignant" else 0
            rows.append(_CorpusRow(
                case_id=name,
                label_idx=label_idx,
                label_str=label_str,
                clue_present=np.asarray(rec.clue_present, dtype=np.uint8),
                chaos_present=np.asarray(rec.chaos_present, dtype=np.uint8),
                embedding=np.asarray(rec.embedding, dtype=np.float32),
            ))
        print(f"[build_index] encoded {len(rows)}/{len(images)}", file=sys.stderr)

    if not rows:
        raise RuntimeError("no images encoded — check corpus CSV and image_dir paths")
    return rows


# ----------------------------------------------------------------------
def write_index(
    rows: Sequence[_CorpusRow],
    index_path: Path = DEFAULT_INDEX_PATH,
    sidecar_path: Path = DEFAULT_SIDECAR_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    *,
    source_corpus: Optional[Path] = None,
    checkpoint:    Optional[Path] = None,
    hnsw_threshold: int = 50_000,
) -> Dict[str, str]:
    """Persist FAISS index + sidecar parquet + manifest. Returns the manifest dict."""
    import faiss

    index_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings = np.vstack([r.embedding for r in rows]).astype(np.float32)
    dim = embeddings.shape[1]

    if len(rows) > hnsw_threshold:
        index = faiss.IndexHNSWFlat(dim, 32)
        index.hnsw.efConstruction = 200
        index_kind = "HNSWFlat"
    else:
        index = faiss.IndexFlatIP(dim)
        index_kind = "FlatIP"
    index.add(embeddings)
    faiss.write_index(index, str(index_path))

    sidecar = pd.DataFrame({
        "row_id":        list(range(len(rows))),
        "case_id":       [r.case_id for r in rows],
        "label_idx":     [r.label_idx for r in rows],
        "label_str":     [r.label_str for r in rows],
        "clue_present":  [r.clue_present.tolist() for r in rows],
        "chaos_present": [r.chaos_present.tolist() for r in rows],
        "embedding":     [r.embedding.tolist() for r in rows],
    })
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar.to_parquet(sidecar_path, index=False)

    manifest = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "index_kind": index_kind,
        "n_rows": len(rows),
        "embedding_dim": int(dim),
        "label_distribution": {
            "benign":    int(sum(1 for r in rows if r.label_idx == 0)),
            "malignant": int(sum(1 for r in rows if r.label_idx == 1)),
        },
        "source_corpus": str(source_corpus) if source_corpus else None,
        "checkpoint":    str(checkpoint)    if checkpoint    else None,
        "checkpoint_sha256": _sha256(Path(checkpoint)) if checkpoint and Path(checkpoint).exists() else None,
        "index_path":    str(index_path),
        "sidecar_path":  str(sidecar_path),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    return manifest


# ----------------------------------------------------------------------
def sanity_check_self_neighbour(
    index_path: Path = DEFAULT_INDEX_PATH,
    sidecar_path: Path = DEFAULT_SIDECAR_PATH,
    sample_size: int = 8,
    rng_seed: int = 0,
) -> bool:
    """
    Spot-check: for ``sample_size`` random sidecar rows, the nearest
    neighbour in the index should be the row itself.

    Returns ``True`` if all spot-checks pass.
    """
    import faiss

    index = faiss.read_index(str(index_path))
    sidecar = pd.read_parquet(sidecar_path)
    rng = np.random.default_rng(rng_seed)
    idxs = rng.choice(len(sidecar), size=min(sample_size, len(sidecar)), replace=False)

    ok = True
    for i in idxs:
        emb = np.asarray(sidecar.loc[i, "embedding"], dtype=np.float32)[None, :]
        _, neighbours = index.search(emb, k=1)
        nn = int(neighbours[0, 0])
        if nn != i:
            ok = False
            print(f"[sanity] row {i} ({sidecar.loc[i,'case_id']}) "
                  f"-> nearest {nn} ({sidecar.loc[nn,'case_id']})  MISMATCH",
                  file=sys.stderr)
    print(f"[sanity] self-neighbour check {'PASS' if ok else 'FAIL'} "
          f"on {len(idxs)} samples", file=sys.stderr)
    return ok


# ----------------------------------------------------------------------
def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Build the agentic retrieval index")
    parser.add_argument("--corpus_csv",    required=True, type=Path)
    parser.add_argument("--image_dir",     required=True, type=Path)
    parser.add_argument("--checkpoint",    required=True, type=Path)
    parser.add_argument("--backbone_name", default=None,
                        help="Override the inspector's auto-detected backbone")
    parser.add_argument("--img_size",      type=int, default=None,
                        help="Override the inspector's auto-detected img_size")
    parser.add_argument("--batch_size",    type=int, default=16)
    parser.add_argument("--device",        default=None)
    parser.add_argument("--index_path",    type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--sidecar_path",  type=Path, default=DEFAULT_SIDECAR_PATH)
    parser.add_argument("--manifest_path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--no_sanity_check", action="store_true")
    args = parser.parse_args(argv)

    rows = encode_corpus(
        corpus_csv=args.corpus_csv,
        image_dir=args.image_dir,
        checkpoint=args.checkpoint,
        backbone_name=args.backbone_name,
        device=args.device,
        img_size=args.img_size,
        batch_size=args.batch_size,
    )
    write_index(
        rows,
        index_path=args.index_path,
        sidecar_path=args.sidecar_path,
        manifest_path=args.manifest_path,
        source_corpus=args.corpus_csv,
        checkpoint=args.checkpoint,
    )
    if not args.no_sanity_check:
        ok = sanity_check_self_neighbour(args.index_path, args.sidecar_path)
        if not ok:
            sys.exit(2)


if __name__ == "__main__":
    _cli()
