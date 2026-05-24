# Retrieval index (`retrieval/`)

A FAISS index built once over a labelled training corpus. The agent
submits typed `RetrievalQuery` objects and gets back labelled cases
with similarity scores. No patient metadata is stored or consumed.

## Building the index

```bash
python -m Agentic_Layer.retrieval.build_index \
    --corpus_csv  Annotated_data/train.csv \
    --image_dir   Annotated_data/Images \
    --checkpoint  CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --backbone_name convnext_base
```

This writes three artefacts under `retrieval/index/`:

| Path | Contents |
| ---- | -------- |
| `faiss.index`     | Inner-product index over L2-normalised embeddings. `IndexFlatIP` for ≤ 50k rows, `IndexHNSWFlat` (M=32) above that. |
| `sidecar.parquet` | `case_id`, `label_idx`, `label_str`, `clue_present`, `chaos_present`, `embedding`. |
| `manifest.json`   | Build timestamp, source corpus path, checkpoint path and sha256, row count, label distribution. |

The build CLI runs a self-neighbour sanity check after writing: a sample
of indexed rows must return themselves as the nearest neighbour. Failures
exit non-zero.

## Querying

```python
from Agentic_Layer.retrieval import load_index, RetrievalQuery
retriever = load_index()
cases = retriever.search(
    embedding=record.embedding,
    query=RetrievalQuery(
        k=10,
        mode="filter",                          # 'pure' | 'filter' | 'rerank'
        clue_constraints={"Grey Blue Structures": True},
        chaos_constraints={"colour_is_chaotic": True},
        intent="support",                       # 'support' | 'refute' | 'explore'
    ),
)
```

* **`pure`**: top-`k` by similarity, ignore constraints.
* **`filter`**: top-`k` among rows where **every** constraint holds.
  Over-fetches (`k*4`) so the filter has candidates to work with.
* **`rerank`**: keep top-`k` by similarity but down-weight mismatches by
  `0.1` per constraint violated.

Hard limits:

* `k ≤ 50` (README §3.3).
* Constraint keys must come from the clue / chaos vocabularies in the
  perception record. Demographic keys are rejected by the schema layer.
