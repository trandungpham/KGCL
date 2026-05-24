# HOWTO — running every verification experiment

All commands run from the repository root (`Model/`, the directory
that contains `CGCL/`, `Annotated_data/`, `chaos_and_clues/`, and
`Agentic/`). The `Agentic` folder name has no space, so Python can
import it directly — no symlink is needed.

> **One-time path setup.**
> ```bash
> cd Model
> export PYTHONPATH=.       # so `Agentic.*` resolves
> ```

---

## 0. Install dependencies

The base `requirements.txt` covers torch / pandas / sklearn. Two extras
are needed for the verification layer (README §9):

```bash
pip install pydantic>=2 faiss-cpu pyarrow
# faiss-gpu if you have CUDA and a large corpus; pyarrow is for parquet.
```

Verify imports:

```bash
python - <<'PY'
import pydantic, faiss, pyarrow, sklearn, pandas, torch
print('pydantic', pydantic.VERSION); print('faiss', faiss.__version__)
print('pyarrow', pyarrow.__version__)
PY
```

---

## 1. Train the perception backbone (already done in `CGCL/`)

```bash
cd CGCL
python train_multitask.py --phase pretrain  --backbone_name convnext_base \
    --max_epochs 100 --batch_size 16 --lambda_align 0.5
python train_multitask.py --phase finetune  --backbone_name convnext_base \
    --lambda_diag 2.0 --task_mode multitask \
    --phase1_ckpt checkpoints/pretrain/convnext_base/best.ckpt
python train_multitask.py --phase calibrate --backbone_name convnext_base \
    --phase2_ckpt checkpoints/finetune/convnext_base/best.ckpt
cd ..
```

The verifier consumes the Phase 3 checkpoint at
`CGCL/checkpoints/calibrate/<backbone>/best.ckpt`. Every command below
assumes that path.

---

## 2. Verify the split is held out (README §6.2)

The 465-image dataset is split into `Annotated_data/{train,val,test}.csv`.
**Do not regenerate the split** — doing so would move originally-train
images into the new test fold and leak the trained checkpoint.

```bash
python -m Agentic.data.split_check \
    --train Annotated_data/train.csv \
    --val   Annotated_data/val.csv \
    --test  Annotated_data/test.csv \
    --cc_corpus chaos_and_clues/train.csv
```

Exits 1 (and prints the offending overlap) on any leak between the
three splits or between any split and the C&C corpus.

---

## 3. Inspect the checkpoint (auto-detection sanity check)

```bash
python -m Agentic.perception.checkpoint_inspect \
    CGCL/checkpoints/calibrate/convnext_base/best.ckpt
```

Expected output names the backbone, out_indices, last_dim, num_clues,
num_chaos, and the auxiliary-layer architecture. Add `--debug` to
dump the actual head/encoder state-dict keys if you hit a load error.

---

## 4. Build the C&C retrieval index (README §6.4)

```bash
python -m Agentic.retrieval.build_index \
    --corpus_csv  chaos_and_clues/train.csv \
    --image_dir   chaos_and_clues/Images \
    --checkpoint  CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --exclude_csv Annotated_data/train.csv Annotated_data/val.csv Annotated_data/test.csv
```

Writes `Agentic/retrieval/index/{faiss.index, sidecar.parquet, manifest.json}`.
The build excludes any image id appearing in the 465-image splits and
runs a self-neighbour sanity check at the end (exit 2 on failure).

Inspect the build provenance:

```bash
cat Agentic/retrieval/index/manifest.json
```

---

## 5. Run V0-V3 (rule-based; no LLM required)

This is the falsification bar — V6 must beat V3 to justify the LLM.

```bash
python -m Agentic.eval.run \
    --test_csv   Annotated_data/test.csv \
    --image_dir  Annotated_data/Images \
    --vector_dir Annotated_data/Vectors \
    --checkpoint CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --out_dir    Agentic/eval/results/rules_only \
    --no_llm
```

Outputs:

* `report.json` — full nested per-variant metrics (per-clue F1, flag
  precision / recall, ECE before/after, Brier, selective curve, Stage D
  case-flag precision, bootstrap CIs).
* `comparison.csv` — one row per variant, headline columns.
* `records/<image>.record.json` — cached perception records.
* `traces/V*/<image>.trace.json` — per-image verified record (open in
  the trace viewer).

---

## 6. Run V4-V7 (LLM variants)

The CLI does not bundle an LLM stub by design — wire one in
programmatically so the model name and version are explicit in the
results.

Example with Anthropic:

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...
```

```python
# run_with_claude.py
import os, anthropic
from pathlib import Path

from Agentic.agent.verifier import VerifierConfig
from Agentic.eval.run import run
from Agentic.retrieval import load_index

def make_claude_llm(model: str = "claude-sonnet-4-6"):
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    def _call(system: str, user: str) -> str:
        resp = client.messages.create(
            model=model, max_tokens=800, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text.strip()
    return _call

run(
    test_csv   =Path("Annotated_data/test.csv"),
    image_dir  =Path("Annotated_data/Images"),
    vector_dir =Path("Annotated_data/Vectors"),
    checkpoint =Path("CGCL/checkpoints/calibrate/convnext_base/best.ckpt"),
    out_dir    =Path("Agentic/eval/results/claude_full"),
    llm        =make_claude_llm("claude-sonnet-4-6"),
    retriever  =load_index(),
)
```

```bash
PYTHONPATH=. python run_with_claude.py
```

This evaluates every variant (V0-V7). V4-V7 use the supplied LLM;
V0-V3 are the same rule-based baselines as §5.

---

## 7. Tune on the val split (do not look at test) — README §6.10

Run the same script against `Annotated_data/val.csv` and sweep the
parameters that matter:

| Param | Where | Defaults swept |
| ----- | ----- | -------------- |
| `--v1_tau` | V1 only | 0.30, 0.40, 0.50, 0.60, 0.70 |
| `AggregatorConfig.flagged_threshold` | aggregator | 2, 3, 4 |
| `AggregatorConfig.joint_conf_floor`  | aggregator | 0.30, 0.40, 0.50 |
| V7 `sim_floor` | V7 only | 0.40, 0.50, 0.60 |

Freeze the winning combination before running on test.

---

## 8. View an individual decision trace

```bash
open Agentic/docs/trace_viewer.html
# drag any *.trace.json from eval/results/<run>/traces/<V*>/ onto the drop zone
```

The viewer colour-codes per-clue verdicts (confirmed / flagged /
downgraded), surfaces the Stage D coherence judgement, and shows the
raw + parsed LLM payloads for every stage.

---

## 9. Cheat sheet

| Step | One-liner |
| ---- | --------- |
| Split | `python -m Agentic.data.split_check --train Annotated_data/train.csv --val Annotated_data/val.csv --test Annotated_data/test.csv --cc_corpus chaos_and_clues/train.csv` |
| Inspect | `python -m Agentic.perception.checkpoint_inspect <ckpt>` |
| Index | `python -m Agentic.retrieval.build_index --corpus_csv chaos_and_clues/train.csv --image_dir chaos_and_clues/Images --checkpoint <ckpt> --exclude_csv Annotated_data/train.csv Annotated_data/val.csv Annotated_data/test.csv` |
| Eval (rule-based) | `python -m Agentic.eval.run --test_csv Annotated_data/test.csv --image_dir Annotated_data/Images --vector_dir Annotated_data/Vectors --checkpoint <ckpt> --out_dir Agentic/eval/results/rules_only --no_llm` |
| Eval (full) | wire an LLM via `Agentic.eval.run.run(... llm=…)` — see §6 above |
| Trace | `open Agentic/docs/trace_viewer.html` |
