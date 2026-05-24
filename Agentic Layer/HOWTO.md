# HOWTO — running every experiment in the Agentic Layer

Every command below is meant to be copy-pasteable. Run them from the
repository root (`Model/`, the directory that contains `CGCL/` and
`Agentic Layer/`). The "Agentic Layer" folder is imported via a one-line
symlink so its space-bearing name does not break Python.

> **One-time path setup.** Python cannot import a package whose folder
> name contains a space. Create an alias once and re-use it everywhere:
> ```bash
> cd "Model"
> ln -sfn "Agentic Layer" agentic_layer    # safe re-runs; no-op if it exists
> export PYTHONPATH=.                       # so 'agentic_layer.*' resolves
> ```
> Add `agentic_layer` to your `.gitignore` if you don't want it checked in.

---

## 0. Install dependencies

The base `requirements.txt` already covers torch / pandas / sklearn.
Two extras are needed for the agentic layer (README §8):

```bash
pip install pydantic>=2.0 faiss-cpu pyarrow
# (faiss-gpu if you have CUDA and a large corpus; pyarrow is for parquet)

# Optional — used by baseline B3 if present:
pip install xgboost
```

Verify everything imports:

```bash
python - <<'PY'
import pydantic, faiss, sklearn, pandas, torch, numpy
print('pydantic', pydantic.VERSION); print('faiss', faiss.__version__)
print('sklearn', sklearn.__version__); print('torch', torch.__version__)
PY
```

---

## 1. Train the perception backbone (Phases 1-3)

Already covered by `Model/CLAUDE.md`. The commands are reproduced here
so a fresh checkout can build the checkpoint the agentic layer consumes.

```bash
cd CGCL

# Phase 1 — pretrain (clue + chaos + spatial alignment, no diagnosis)
python train_multitask.py --phase pretrain \
    --backbone_name convnext_base \
    --max_epochs 100 --batch_size 16 \
    --lambda_align 0.5

# Phase 2 — finetune from the Phase 1 checkpoint
python train_multitask.py --phase finetune \
    --backbone_name convnext_base \
    --lambda_diag 2.0 --task_mode multitask \
    --phase1_ckpt checkpoints/pretrain/convnext_base/best.ckpt

# Phase 3 — calibrate the auxiliary confidence layer only
python train_multitask.py --phase calibrate \
    --backbone_name convnext_base \
    --phase2_ckpt checkpoints/finetune/convnext_base/best.ckpt

cd ..
```

The final checkpoint lives at
`CGCL/checkpoints/calibrate/convnext_base/best.ckpt` — every agentic
command below assumes that path.

---

## 2. Prepare the existing splits (README §6.2)

> **Important.** CGCL was trained on the splits already in
> `Annotated_data/{train,val,test}.csv`. Creating a fresh
> lesion-grouped split here would move originally-train images into the
> new test fold and leak the backbone into evaluation. We re-use the
> existing CSVs verbatim and only **add** the columns the agentic layer
> needs.

### 2.1 Enrich the existing splits

Adds `binary_label` to all three splits and marks
`is_pathology_confirmed` on the test split. Originals stay untouched —
enriched copies land under `Agentic Layer/data/splits/existing/`.

```bash
python -m agentic_layer.data.prepare_splits --summarise
```

Expected output for this repo:

```
split        in    out   benign    malig    patho  path
train       325    325      240       85        -  Agentic Layer/data/splits/existing/train.csv
val          70     70       52       18        -  Agentic Layer/data/splits/existing/val.csv
test         70     70       51       19        0  Agentic Layer/data/splits/existing/test.csv
```

Non-default source / output directories:

```bash
python -m agentic_layer.data.prepare_splits \
    --source_dir Annotated_data \
    --out_dir    "Agentic Layer/data/splits/existing"
```

### 2.2 Verify no test image leaked into other phase CSVs

The three CSVs we just enriched are already disjoint by construction,
but the leakage check still flags any test image that ever appeared in
a Phase 1 / Phase 2 / Phase 3 training feed (which would be a problem).

```bash
python -m agentic_layer.data.leakage_check \
    --train "Agentic Layer/data/splits/existing/train.csv" \
    --val   "Agentic Layer/data/splits/existing/val.csv" \
    --test  "Agentic Layer/data/splits/existing/test.csv" \
    --phase_csv \
        Annotated_data/train.csv \
        Annotated_data/val.csv \
        chaos_and_clues/train.csv \
        skincancer_full/phase1.csv
```

Train ∩ Phase 1 / Phase 2 corpora is **expected** (it's the same data).
What's *not* expected is the test fold overlapping anything — that's
what makes the CLI exit 1.

> **Skip `agentic_layer.data.lesion_split` entirely on this repo.**
> The module is kept for situations where you have a raw annotations
> CSV with no pre-existing split, but using it here would invalidate
> the trained checkpoint.

---

## 3. Build the FAISS retrieval index (README §6.4)

Encodes the train split with the Phase 3 model and builds the index +
sidecar parquet + manifest. The build CLI runs a self-neighbour sanity
check at the end and exits 2 on failure.

`--backbone_name` and `--img_size` are auto-detected from the
checkpoint (see §3.1), so the minimum invocation is:

```bash
python -m agentic_layer.retrieval.build_index \
    --corpus_csv  "Agentic Layer/data/splits/existing/train.csv" \
    --image_dir   Annotated_data/Images \
    --checkpoint  CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --batch_size  16
```

Pass `--backbone_name` / `--img_size` only when you want to override the
detected values.

### 3.1 Inspect a checkpoint manually

Each model variant (ResNet50, ConvNeXt, EfficientNet, Swin) and each
training run (different `num_aux_agents` / `aux_agent_hidden_dim`)
produces a different architecture. The inspector reads the saved
state-dict and tells you exactly what's needed to instantiate it —
useful when a load fails or before mixing checkpoints across runs.

```bash
python -m agentic_layer.perception.checkpoint_inspect \
    CGCL/checkpoints/calibrate/convnext_base/best.ckpt
```

Sample output:

```
checkpoint:   CGCL/checkpoints/calibrate/convnext_base/best.ckpt
phase:        calibrate
backbone:     convnext_base
last_dim:     1024
num_clues:    9
num_chaos:    2
img_size:     224
use_agentic_aux:      True
num_aux_agents:       4
aux_agent_hidden_dim: 256
clue_thresholds:      present
```

Add `--json` for machine-readable output (used by other scripts).

Artefacts land under `Agentic Layer/retrieval/index/`:

* `faiss.index` — inner-product index over L2-normalised embeddings
* `sidecar.parquet` — `case_id, label_*, clue_present, chaos_present, embedding`
* `manifest.json` — build provenance + checkpoint sha256

Inspect provenance:

```bash
cat "Agentic Layer/retrieval/index/manifest.json"
```

---

## 4. Encode evaluation perception records (cache)

Both the calibration step and the evaluation runner read per-image JSON
records from a cache directory. Build it once:

```bash
mkdir -p "Agentic Layer/eval/records"
python - <<'PY'
import sys, pandas as pd
from pathlib import Path
sys.path.insert(0, '.')
from agentic_layer.perception.inference import PerceptionModel

model = PerceptionModel(
    checkpoint='CGCL/checkpoints/calibrate/convnext_base/best.ckpt',
    # backbone_name/img_size auto-detected; override only if needed.
)
cache = Path('Agentic Layer/eval/records')
cache.mkdir(parents=True, exist_ok=True)

for csv in [
    'Agentic Layer/data/splits/existing/val.csv',
    'Agentic Layer/data/splits/existing/test.csv',
]:
    df = pd.read_csv(csv)
    for image_id in df['image'].astype(str):
        out = cache / f'{image_id}.record.json'
        if out.exists():
            continue
        rec = model.predict(Path('Annotated_data/Images') / f'{image_id}.jpg')
        out.write_text(rec.to_json(indent=2))
        print(image_id)
PY
```

To also cache the **retrieved cases** per record (needed by the
calibrator's grid sweep), do one pass through `Retriever`:

```bash
python - <<'PY'
import sys, json, pandas as pd
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, '.')
from agentic_layer.perception.record import PerceptionRecord
from agentic_layer.retrieval import load_index, RetrievalQuery

retriever = load_index()
cache = Path('Agentic Layer/eval/records')
for record_path in cache.glob('*.record.json'):
    image_id = record_path.stem.replace('.record', '')
    out = cache / f'{image_id}.retrieval.json'
    if out.exists():
        continue
    rec = PerceptionRecord.from_json(record_path.read_text())
    cases = retriever.search(rec.embedding, RetrievalQuery(k=20, mode='pure'))
    out.write_text(json.dumps([asdict(c) for c in cases], indent=2))
PY
```

---

## 5. Calibrate the aggregator on the validation set (README §6.8)

```bash
python -m agentic_layer.eval.calibrate_aggregator \
    --val_csv     "Agentic Layer/data/splits/existing/val.csv" \
    --records_dir "Agentic Layer/eval/records" \
    --out         "Agentic Layer/eval/calibration.json" \
    --ece_ceiling 0.10
```

The script grid-searches `α`, `β`, `τ_abstain`, `τ_conf`, `τ_entropy`
and selects the combination that maximises sensitivity @ 90% specificity
subject to `ECE ≤ --ece_ceiling`. The full sweep is preserved alongside
the best combo so you can re-rank by a different objective.

---

## 6. Run baselines and the full evaluation (README §§6.9, 6.10)

### 6.1 Deterministic baselines only (no LLM required)

Runs B1-B5 with bootstrap CIs, pathology subset, per-class breakdown.

```bash
python -m agentic_layer.eval.run \
    --train_csv  "Agentic Layer/data/splits/existing/train.csv" \
    --val_csv    "Agentic Layer/data/splits/existing/val.csv" \
    --test_csv   "Agentic Layer/data/splits/existing/test.csv" \
    --image_dir  Annotated_data/Images \
    --checkpoint CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --out_dir    "Agentic Layer/eval/results/deterministic" \
    --no_llm
```

### 6.2 Full pipeline with the agentic loop (B6 + B7 + ablations)

By default the CLI plugs in the bundled `random_policy_llm` stub. Swap
it for a real LLM by importing `agentic_layer.eval.run.run(...)` from a
Python entry point and passing your `LLMCallable` (see §8 below).

```bash
python -m agentic_layer.eval.run \
    --train_csv  "Agentic Layer/data/splits/existing/train.csv" \
    --val_csv    "Agentic Layer/data/splits/existing/val.csv" \
    --test_csv   "Agentic Layer/data/splits/existing/test.csv" \
    --image_dir  Annotated_data/Images \
    --checkpoint CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --out_dir    "Agentic Layer/eval/results/full_random_stub"
```

The report is written to `<out_dir>/report.json` and includes:

* `primary` — B1-B7 metrics on the full test set
* `pathology` — same metrics on the pathology-confirmed subset
* `per_class` — per-source-class accuracy / error counts (B1)
* `selective` — selective-accuracy / coverage curve for B4 and B7
* `ablations` — retrieval_off, confidence_gating_off, random_policy_llm

### 6.3 Force re-encoding (e.g. after swapping the checkpoint)

```bash
python -m agentic_layer.eval.run ... --force_encode
```

### 6.4 Sweep every backbone at once

Use `eval.run_all_backbones` to evaluate every backbone checkpoint
side-by-side. The sweep:

* discovers checkpoints by glob (default `CGCL/checkpoints/calibrate/*/best.ckpt`)
  or via an explicit `--checkpoints` list,
* gives each backbone its **own** perception cache and FAISS index (the
  embedding dimension differs across backbones, so they cannot share),
* runs the full `eval.run` pipeline per backbone,
* aggregates everything into a comparison CSV + JSON.

Auto-discovery — train every backbone first, then sweep:

```bash
python -m agentic_layer.eval.run_all_backbones \
    --train_csv "Agentic Layer/data/splits/existing/train.csv" \
    --val_csv   "Agentic Layer/data/splits/existing/val.csv" \
    --test_csv  "Agentic Layer/data/splits/existing/test.csv" \
    --image_dir Annotated_data/Images \
    --out_dir   "Agentic Layer/eval/results/all_backbones"
```

Explicit list (handy when checkpoints live in non-standard places):

```bash
python -m agentic_layer.eval.run_all_backbones \
    --train_csv "Agentic Layer/data/splits/existing/train.csv" \
    --val_csv   "Agentic Layer/data/splits/existing/val.csv" \
    --test_csv  "Agentic Layer/data/splits/existing/test.csv" \
    --image_dir Annotated_data/Images \
    --out_dir   "Agentic Layer/eval/results/all_backbones" \
    --checkpoints \
        CGCL/checkpoints/calibrate/resnet50/best.ckpt \
        CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
        CGCL/checkpoints/calibrate/efficientnet_b3/best.ckpt \
        CGCL/checkpoints/calibrate/swin_base_patch4_window7_224/best.ckpt \
        
    --names resnet50 convnext_base efficientnet_b3 swin_base
```

Output layout:

```
Agentic Layer/eval/results/all_backbones/
├── comparison.csv                       — flat one-row-per-(backbone, baseline)
├── comparison.json                      — full nested results
├── resnet50/
│   ├── records/                         — per-backbone perception cache
│   ├── retrieval_index/
│   │   ├── faiss.index
│   │   ├── sidecar.parquet
│   │   └── manifest.json
│   └── report.json                      — eval.run output for this backbone
├── convnext_base/...
├── efficientnet_b3/...
└── swin_base/...
```

The CSV is the comparison view — open in any spreadsheet to compare
B1-B7 across backbones (AUROC + bootstrap CI, sens @ spec 80/90/95,
ECE, balanced accuracy, abstain rate).

Useful flags:

| Flag | Effect |
| ---- | ------ |
| `--no_llm`        | Skip B6/B7/ablations on every backbone — deterministic baselines only. |
| `--force_encode`  | Re-encode every backbone's perception cache (slow). |
| `--force_index`   | Rebuild every backbone's FAISS index even if cached. |
| `--no_sanity`     | Skip the self-neighbour sanity check after each index build. |

One failing backbone does **not** abort the sweep — the offender lands
in `comparison.csv` with `status=failed` and an error string, and the
rest of the table is still produced.

---

## 7. Run the agentic loop on one image (smoke test)

Useful when wiring up a new LLM. Drops a trace file you can open in the
viewer.

```bash
python - <<'PY'
import sys, json
from pathlib import Path
sys.path.insert(0, '.')

from agentic_layer.agent.loop import AgentLoop, LoopConfig
from agentic_layer.eval.run import random_policy_llm
from agentic_layer.perception.inference import PerceptionModel
from agentic_layer.retrieval import load_index

model     = PerceptionModel(
    checkpoint='CGCL/checkpoints/calibrate/convnext_base/best.ckpt',
)
retriever = load_index()
loop      = AgentLoop(
    retriever=retriever,
    llm=random_policy_llm(seed=0),
    loop_config=LoopConfig(trace_dir=Path('Agentic Layer/eval/traces')),
)

record   = model.predict('Annotated_data/Images/ISIC_0000287.jpg')
decision = loop.run(record)
print(json.dumps({
    'image_id': decision.image_id,
    'label':    decision.label,
    'score':    decision.score,
    'abstain':  decision.abstain,
    'reasons':  decision.abstain_reasons,
    'trace':    decision.trace_path,
}, indent=2))
PY
```

---

## 8. Plug in a real LLM (Claude / GPT / open-weight)

`AgentLoop` accepts any callable of type
`Callable[[system_prompt, user_msg], str]` — the return value is the
**raw JSON** for one of the four typed actions. Example Anthropic
adapter (requires `pip install anthropic`):

```python
# anthropic_llm.py
import os, json, anthropic

def make_claude_llm(model: str = 'claude-sonnet-4-6'):
    client = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'])
    def _call(system: str, user: str) -> str:
        resp = client.messages.create(
            model=model,
            max_tokens=400,
            system=system,
            messages=[{'role': 'user', 'content': user}],
        )
        # The model is instructed to reply with a single JSON object.
        return resp.content[0].text.strip()
    return _call
```

Use it from the evaluation runner:

```bash
python - <<'PY'
import sys; sys.path.insert(0, '.')
from pathlib import Path
from anthropic_llm import make_claude_llm
from agentic_layer.eval.run import run

run(
    train_csv  =Path('Agentic Layer/data/splits/existing/train.csv'),
    val_csv    =Path('Agentic Layer/data/splits/existing/val.csv'),
    test_csv   =Path('Agentic Layer/data/splits/existing/test.csv'),
    image_dir  =Path('Annotated_data/Images'),
    checkpoint =Path('CGCL/checkpoints/calibrate/convnext_base/best.ckpt'),
    out_dir    =Path('Agentic Layer/eval/results/full_claude'),
    llm        =make_claude_llm(),
)
PY
```

---

## 9. View an individual decision trace

`AgentLoop` writes one JSON file per image when `trace_dir` is set.
Open the bundled HTML viewer in any browser:

```bash
open "Agentic Layer/docs/trace_viewer.html"
# then drag a *.trace.json file onto the drop zone
```

---

## 10. Reproducibility hooks

Seed everything (numpy, torch, hash, faiss-construction RNG):

```python
from agentic_layer.agent.seed import seed_everything
seed_everything(0)
```

The FAISS manifest already pins the checkpoint sha256 + source CSV. To
reproduce a result end-to-end:

1. Check out the same commit.
2. Rebuild the splits with the same `--seed`.
3. Run `build_index` with the same checkpoint — the manifest sha256
   must match the recorded one.
4. Re-run `eval.run` with the same `--out_dir` and the same `LLMCallable`.

---

## Cheat sheet

| Step | One-liner |
| ---- | --------- |
| Prep  | `python -m agentic_layer.data.prepare_splits --summarise` |
| Leak  | `python -m agentic_layer.data.leakage_check --train "Agentic Layer/data/splits/existing/train.csv" --val "Agentic Layer/data/splits/existing/val.csv" --test "Agentic Layer/data/splits/existing/test.csv"` |
| Inspect | `python -m agentic_layer.perception.checkpoint_inspect <ckpt>` |
| Index | `python -m agentic_layer.retrieval.build_index --corpus_csv "Agentic Layer/data/splits/existing/train.csv" --image_dir Annotated_data/Images --checkpoint .../best.ckpt` |
| Calib | `python -m agentic_layer.eval.calibrate_aggregator --val_csv "Agentic Layer/data/splits/existing/val.csv" --records_dir "Agentic Layer/eval/records" --out "Agentic Layer/eval/calibration.json"` |
| Eval  | `python -m agentic_layer.eval.run --train_csv "Agentic Layer/data/splits/existing/train.csv" --val_csv "Agentic Layer/data/splits/existing/val.csv" --test_csv "Agentic Layer/data/splits/existing/test.csv" --image_dir Annotated_data/Images --checkpoint .../best.ckpt --out_dir "Agentic Layer/eval/results/full"` |
| All BB | `python -m agentic_layer.eval.run_all_backbones --train_csv "Agentic Layer/data/splits/existing/train.csv" --val_csv "Agentic Layer/data/splits/existing/val.csv" --test_csv "Agentic Layer/data/splits/existing/test.csv" --image_dir Annotated_data/Images --out_dir "Agentic Layer/eval/results/all_backbones"` |
| View  | `open "Agentic Layer/docs/trace_viewer.html"` |
