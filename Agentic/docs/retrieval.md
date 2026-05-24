# C&C retrieval index (`retrieval/`)

A FAISS index built once over the labelled C&C corpus
(`chaos_and_clues/`). Used **only** by V7's deterministic sanity check.
The core V0-V6 pipeline does not consult the index.

## What the index contains

For each indexed image:

* `case_id` — image identifier (filename stem)
* `clue_present[K]` — 0/1 clue annotation vector (K = num_clues)
* `chaos_present[2]` — 0/1 chaos annotation
* `embedding[D]` — L2-normalised pooled embedding

**The index does NOT contain a diagnosis label** (per README §3.2). This
is enforced by `build_index.write_index`.

## Building the index

```bash
python -m Agentic.retrieval.build_index \
    --corpus_csv  chaos_and_clues/train.csv \
    --image_dir   chaos_and_clues/Images \
    --checkpoint  CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --exclude_csv Annotated_data/train.csv Annotated_data/val.csv Annotated_data/test.csv
```

`--exclude_csv` is the disjointness audit: any image id appearing in
the supplied CSVs is dropped from the corpus *before* encoding, so the
index can never overlap with the perception model's train/val/test
split. The build also runs a self-neighbour sanity check at the end
and exits 2 on failure.

Artefacts land under `Agentic/retrieval/index/`:

| Path | Contents |
| ---- | -------- |
| `faiss.index`     | Inner-product index over L2-normalised embeddings. |
| `sidecar.parquet` | `row_id, case_id, clue_present, chaos_present, embedding`. |
| `manifest.json`   | Build timestamp, source CSV, checkpoint sha256, row count, embedding dim, policy note. |

## Querying

```python
from Agentic.retrieval import load_index, RetrievalQuery
retriever = load_index()
cases = retriever.search(
    embedding=record.embedding,
    query=RetrievalQuery(k=5, require_clue="Grey Blue Structures"),
)
```

V7 calls this in a loop over the V6 verified record's confirmed clues
and downgrades to `flagged` whenever the input is far from the cluster
of clue-positive neighbours.
