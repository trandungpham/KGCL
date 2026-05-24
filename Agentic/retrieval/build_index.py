"""
Build the FAISS retrieval index over the labelled C&C corpus.

This index is the substrate for the optional Stage A+D sanity check
described in README §3.3. Per the framework's non-goals (§2), the index
does **not** carry diagnosis labels — only clue / chaos presence vectors
plus the L2-normalised pooled embedding. Diagnosis is never input to,
nor inferred from, the index.

Workflow
--------
1. Load the C&C corpus CSV (`chaos_and_clues/train.csv` by default).
2. Filter against the 465-image train/val/test set (we never index
   anything that appears in those CSVs).
3. Encode each image with the Phase 3 model.
4. Persist `faiss.index`, `sidecar.parquet`, `manifest.json` under
   `Agentic/retrieval/index/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Set

import numpy as np
import pandas as pd


DEFAULT_INDEX_PATH    = Path(__file__).parent / "index" / "faiss.index"
DEFAULT_SIDECAR_PATH  = Path(__file__).parent / "index" / "sidecar.parquet"
DEFAULT_MANIFEST_PATH = Path(__file__).parent / "index" / "manifest.json"


@dataclass
class _CorpusRow:
    case_id: str
    clue_present:  np.ndarray   # uint8 [K]
    chaos_present: np.ndarray   # uint8 [2]
    embedding:     np.ndarray   # float32 [D], L2-normalised


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------
def _read_disjointness_set(csv_paths: Sequence[Path], image_col: str = "image") -> Set[str]:
    out: Set[str] = set()
    for p in csv_paths:
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if image_col in df.columns:
            out.update(df[image_col].astype(str).str.strip())
    return out


def encode_corpus(
    corpus_csv: Path,
    image_dir:  Path,
    checkpoint: Path,
    *,
    image_col:  str = "image",
    image_ext:  str = ".jpg",
    batch_size: int = 16,
    device:     Optional[str] = None,
    exclude_image_csvs: Sequence[Path] = (),
) -> List[_CorpusRow]:
    """
    Run the Phase 3 model over every row of ``corpus_csv``. Skip any
    image whose id appears in ``exclude_image_csvs`` (use this to
    enforce zero overlap with the 465-image train/val/test set).
    """
    from ..perception.inference import PerceptionModel

    df = pd.read_csv(corpus_csv)
    exclude = _read_disjointness_set(exclude_image_csvs, image_col=image_col)
    if exclude:
        before = len(df)
        df = df[~df[image_col].astype(str).str.strip().isin(exclude)].reset_index(drop=True)
        if len(df) < before:
            print(f"[build_index] excluded {before - len(df)} corpus rows that overlap "
                  f"with the held-out splits", file=sys.stderr)

    model = PerceptionModel(checkpoint=checkpoint, device=device)

    rows: List[_CorpusRow] = []
    paths_all   = [image_dir / f"{name}{image_ext}" for name in df[image_col].astype(str)]
    valid_pairs = [(p, name) for p, name in zip(paths_all, df[image_col].astype(str))
                   if p.exists()]
    if len(valid_pairs) < len(paths_all):
        print(f"[build_index] {len(paths_all) - len(valid_pairs)} images missing on disk; "
              f"skipping them", file=sys.stderr)

    for start in range(0, len(valid_pairs), batch_size):
        chunk = valid_pairs[start:start + batch_size]
        recs = model.predict_batch([p for p, _ in chunk])
        for (_, name), rec in zip(chunk, recs):
            rows.append(_CorpusRow(
                case_id=name,
                clue_present=np.asarray([int(c.is_present) for c in rec.clues], dtype=np.uint8),
                chaos_present=np.asarray([int(c.is_present) for c in rec.chaos], dtype=np.uint8),
                embedding=np.asarray(rec.embedding, dtype=np.float32),
            ))
        print(f"[build_index] encoded {len(rows)}/{len(valid_pairs)}", file=sys.stderr)

    if not rows:
        raise RuntimeError("no images encoded — check corpus CSV, image_dir, and exclusions")
    return rows


# ----------------------------------------------------------------------
def write_index(
    rows: Sequence[_CorpusRow],
    index_path:    Path = DEFAULT_INDEX_PATH,
    sidecar_path:  Path = DEFAULT_SIDECAR_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    *,
    source_corpus: Optional[Path] = None,
    checkpoint:    Optional[Path] = None,
    hnsw_threshold: int = 50_000,
) -> dict:
    import faiss

    index_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings = np.vstack([r.embedding for r in rows]).astype(np.float32)
    dim = int(embeddings.shape[1])

    if len(rows) > hnsw_threshold:
        index = faiss.IndexHNSWFlat(dim, 32)
        index.hnsw.efConstruction = 200
        kind = "HNSWFlat"
    else:
        index = faiss.IndexFlatIP(dim)
        kind = "FlatIP"
    index.add(embeddings)
    faiss.write_index(index, str(index_path))

    sidecar = pd.DataFrame({
        "row_id":        list(range(len(rows))),
        "case_id":       [r.case_id for r in rows],
        # README §3.2: no diagnosis label, no metadata.
        "clue_present":  [r.clue_present.tolist()  for r in rows],
        "chaos_present": [r.chaos_present.tolist() for r in rows],
        "embedding":     [r.embedding.tolist()     for r in rows],
    })
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar.to_parquet(sidecar_path, index=False)

    manifest = {
        "built_at":          time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "index_kind":        kind,
        "n_rows":            len(rows),
        "embedding_dim":     dim,
        "source_corpus":     str(source_corpus) if source_corpus else None,
        "checkpoint":        str(checkpoint)    if checkpoint    else None,
        "checkpoint_sha256": _sha256(Path(checkpoint)) if checkpoint and Path(checkpoint).exists() else None,
        "index_path":        str(index_path),
        "sidecar_path":      str(sidecar_path),
        "policy":            "no diagnosis label, no patient metadata (README §3.2)",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    return manifest


# ----------------------------------------------------------------------
def sanity_check_self_neighbour(
    index_path:   Path = DEFAULT_INDEX_PATH,
    sidecar_path: Path = DEFAULT_SIDECAR_PATH,
    sample_size:  int = 8, rng_seed: int = 0,
) -> bool:
    """For a random sample of indexed rows, nearest neighbour == self."""
    import faiss
    index = faiss.read_index(str(index_path))
    sidecar = pd.read_parquet(sidecar_path)
    rng = np.random.default_rng(rng_seed)
    idxs = rng.choice(len(sidecar), size=min(sample_size, len(sidecar)), replace=False)

    ok = True
    for i in idxs:
        emb = np.asarray(sidecar.loc[i, "embedding"], dtype=np.float32)[None, :]
        _, nbrs = index.search(emb, k=1)
        if int(nbrs[0, 0]) != int(i):
            ok = False
            print(f"[sanity] row {i} ({sidecar.loc[i,'case_id']}) "
                  f"-> nearest {int(nbrs[0,0])}  MISMATCH", file=sys.stderr)
    print(f"[sanity] self-neighbour check {'PASS' if ok else 'FAIL'} "
          f"on {len(idxs)} samples", file=sys.stderr)
    return ok


# ----------------------------------------------------------------------
def _cli(argv=None):
    parser = argparse.ArgumentParser(description="Build the Agentic C&C retrieval index")
    parser.add_argument("--corpus_csv",    required=True, type=Path)
    parser.add_argument("--image_dir",     required=True, type=Path)
    parser.add_argument("--checkpoint",    required=True, type=Path)
    parser.add_argument("--exclude_csv",   nargs="*", type=Path, default=[],
                        help="Image CSVs whose ids must NOT appear in the index "
                             "(usually: Annotated_data/{train,val,test}.csv)")
    parser.add_argument("--batch_size",    type=int, default=16)
    parser.add_argument("--device",        default=None)
    parser.add_argument("--image_ext",     default=".jpg")
    parser.add_argument("--index_path",    type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--sidecar_path",  type=Path, default=DEFAULT_SIDECAR_PATH)
    parser.add_argument("--manifest_path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--no_sanity_check", action="store_true")
    args = parser.parse_args(argv)

    rows = encode_corpus(
        corpus_csv=args.corpus_csv, image_dir=args.image_dir, checkpoint=args.checkpoint,
        batch_size=args.batch_size, device=args.device, image_ext=args.image_ext,
        exclude_image_csvs=args.exclude_csv,
    )
    write_index(
        rows, index_path=args.index_path, sidecar_path=args.sidecar_path,
        manifest_path=args.manifest_path,
        source_corpus=args.corpus_csv, checkpoint=args.checkpoint,
    )
    if not args.no_sanity_check:
        if not sanity_check_self_neighbour(args.index_path, args.sidecar_path):
            sys.exit(2)


if __name__ == "__main__":
    _cli()
