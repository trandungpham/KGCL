# HOWTO — running every adjudication experiment

All commands run from `Model/` (the directory that contains `CGCL/`,
`Annotated_data/`, `chaos_and_clues/`, and `Agentic/`). The folder
name has no space so Python imports it directly.

> **One-time path setup**
> ```bash
> cd Model
> export PYTHONPATH=.     # so `Agentic.*` resolves
> ```

---

## 0. Install dependencies

```bash
pip install pydantic>=2 pyarrow
# torch / pytorch-lightning / timm / sklearn / pandas / cv2 come from the
# base requirements.txt that CGCL already uses.
```

Verify:

```bash
python - <<'PY'
import pydantic, pyarrow, torch, pytorch_lightning, timm, sklearn, pandas, cv2
print('pydantic', pydantic.VERSION)
PY
```

---

## 1. Train the multi-task perception backbone (already done)

```bash
cd CGCL
python train_multitask.py --phase pretrain   --backbone_name convnext_base \
    --max_epochs 100 --batch_size 16 --lambda_align 0.5
python train_multitask.py --phase finetune   --backbone_name convnext_base \
    --lambda_diag 2.0 --task_mode multitask \
    --phase1_ckpt checkpoints/pretrain/convnext_base/best.ckpt
python train_multitask.py --phase calibrate  --backbone_name convnext_base \
    --phase2_ckpt checkpoints/finetune/convnext_base/best.ckpt
cd ..
```

The framework consumes:
* the Phase 1 checkpoint (`CGCL/checkpoints/pretrain/<backbone>/best.ckpt`)
  to **initialise the specialists**;
* the Phase 3 checkpoint (`CGCL/checkpoints/calibrate/<backbone>/best.ckpt`)
  for the **multi-task opinions** at inference.

---

## 2. Audit overlap between C&C and Annotated_data (§6.2)

```bash
python -m Agentic.specialists.overlap_audit \
    --cc_csv         chaos_and_clues/train.csv \
    --cc_image_dir   chaos_and_clues/Images \
    --target_csv     Annotated_data/train.csv Annotated_data/val.csv Annotated_data/test.csv \
    --target_image_dir Annotated_data/Images
```

Exit 1 on any overlap (filename + optional `--content_check` sha256).

---

## 3. Inspect the checkpoints (auto-detection sanity check)

```bash
python -m Agentic.perception.checkpoint_inspect \
    CGCL/checkpoints/calibrate/convnext_base/best.ckpt
python -m Agentic.perception.checkpoint_inspect \
    CGCL/checkpoints/pretrain/convnext_base/best.ckpt
```

Prints backbone / out_indices / num_aux_agents / aux_agent_hidden_dim.
`--debug` dumps head/encoder keys when a load fails.

---

## 4. Train the 11 specialists

The user's strategy (§6.4 + override): init the encoder from Phase 1
(pretrained on chaos_and_clues), train the binary head on
chaos_and_clues, optionally fine-tune on Annotated_data train.

### 4.1 Single concept

```bash
python -m Agentic.specialists.train_specialist \
    --concept_name "Grey Blue Structures" --concept_kind clue \
    --init_ckpt    CGCL/checkpoints/pretrain/convnext_base/best.ckpt \
    --cc_train_csv  chaos_and_clues/train.csv \
    --cc_image_dir  chaos_and_clues/Images \
    --cc_vector_dir chaos_and_clues/Vectors \
    --finetune_csv        Annotated_data/train.csv \
    --finetune_image_dir  Annotated_data/Images \
    --finetune_vector_dir Annotated_data/Vectors \
    --max_epochs 30 --finetune_epochs 10
```

Saves `Agentic/specialists/checkpoints/grey_blue_structures.ckpt`.

### 4.2 All 11 in a loop

```bash
for clue in \
  "Eccentric Structureless Area" "Thick Lines" "Grey Blue Structures" \
  "Black Dots & Clods" "Radial Lines / Pseudopods" "White Lines" \
  "Polymorphous Vessels" "Parallel Ridge Lines" "Angulated Lines"; do
  python -m Agentic.specialists.train_specialist \
    --concept_name "$clue" --concept_kind clue \
    --init_ckpt    CGCL/checkpoints/pretrain/convnext_base/best.ckpt \
    --cc_train_csv  chaos_and_clues/train.csv \
    --cc_image_dir  chaos_and_clues/Images \
    --cc_vector_dir chaos_and_clues/Vectors \
    --finetune_csv        Annotated_data/train.csv \
    --finetune_image_dir  Annotated_data/Images \
    --finetune_vector_dir Annotated_data/Vectors
done

for chaos in "structure_is_chaotic" "colour_is_chaotic"; do
  python -m Agentic.specialists.train_specialist \
    --concept_name "$chaos" --concept_kind chaos \
    --init_ckpt    CGCL/checkpoints/pretrain/convnext_base/best.ckpt \
    --cc_train_csv  chaos_and_clues/train.csv \
    --cc_image_dir  chaos_and_clues/Images \
    --cc_vector_dir chaos_and_clues/Vectors \
    --finetune_csv        Annotated_data/train.csv \
    --finetune_image_dir  Annotated_data/Images \
    --finetune_vector_dir Annotated_data/Vectors
done
```

### 4.3 Add `--unfreeze_all` to fine-tune the whole network

Default fine-tune step trains the head only (encoder frozen). Pass
`--unfreeze_all` to let the encoder move during the Annotated_data
stage:

```bash
python -m Agentic.specialists.train_specialist ... --unfreeze_all
```

---

## 5. Sanity-check the specialist ensemble

```bash
python - <<'PY'
import sys; sys.path.insert(0, '.')
from Agentic.specialists import SpecialistEnsemble
ens = SpecialistEnsemble(ckpt_dir="Agentic/specialists/checkpoints")
preds = ens.predict_record("Annotated_data/Images/ISIC_0000287.jpg")
for p in preds:
    print(f"{p.name:30s} kind={p.kind:5s} prob={p.prob:.3f} conf={p.confidence:.3f}")
PY
```

Missing specialists are reported once and serve `nan` for that concept;
the gate treats those cells as agree and routes them via multi-task.

---

## 6. Run V0-V4 (deterministic baselines; no LLM required)

V3 and V4 are the falsification bar — V5 must beat them on
disagree-case macro F1.

```bash
python -m Agentic.eval.run \
    --val_csv         Annotated_data/val.csv \
    --test_csv        Annotated_data/test.csv \
    --image_dir       Annotated_data/Images \
    --vector_dir      Annotated_data/Vectors \
    --checkpoint      CGCL/checkpoints/calibrate/convnext_base/best.ckpt \
    --specialist_dir  Agentic/specialists/checkpoints \
    --out_dir         Agentic/eval/results/rules_only \
    --target_adjudication_rate 0.20 \
    --no_llm
```

Outputs under `<out_dir>/`:
* `val/{records,specialists}/` — perception cache + specialist preds (val)
* `test/{records,specialists}/` — same (test)
* `report.json` — full nested per-variant metrics + bootstrap CIs
* `comparison.csv` — one row per variant, headline columns

---

## 7. Run V5 (full pipeline with LLM adjudication)

The CLI does not bundle an LLM stub — wire one in programmatically
so the model name + version land in the report.

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...
```

```python
# run_with_claude.py
import os, anthropic
from pathlib import Path
from Agentic.eval.run import run

def claude_llm(model="claude-sonnet-4-6"):
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    def _call(system: str, user: str) -> str:
        resp = client.messages.create(
            model=model, max_tokens=400, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text.strip()
    return _call

run(
    val_csv=        Path("Annotated_data/val.csv"),
    test_csv=       Path("Annotated_data/test.csv"),
    image_dir=      Path("Annotated_data/Images"),
    vector_dir=     Path("Annotated_data/Vectors"),
    checkpoint=     Path("CGCL/checkpoints/calibrate/convnext_base/best.ckpt"),
    specialist_dir= Path("Agentic/specialists/checkpoints"),
    out_dir=        Path("Agentic/eval/results/claude_full"),
    llm=            claude_llm("claude-sonnet-4-6"),
    llm_model_name= "claude-sonnet-4-6",
    target_adjudication_rate=0.20,
)
```

```bash
PYTHONPATH=. python run_with_claude.py
```

Per-image per-concept traces land under
`Agentic/eval/results/claude_full/test/traces/`.

---

## 8. Sensitivity to the adjudication rate (§5.4)

Repeat §7 at multiple target rates:

```bash
for r in 0.10 0.20 0.30; do
  PYTHONPATH=. python run_with_claude.py --rate $r   # add a --rate argparse hook to your driver
done
```

Or call `Agentic.eval.run.run()` directly with different
`target_adjudication_rate` values.

---

## 9. View an individual adjudication trace

```bash
open Agentic/docs/trace_viewer.html
# drag any *.trace.json from <out_dir>/test/traces/ onto the drop zone
```

The viewer colour-codes the LLM choice (multi / spec / abstain /
fallback), highlights the concept under adjudication, and shows the
raw + parsed LLM payloads.

---

## 10. Cheat sheet

| Step | One-liner |
| ---- | --------- |
| Overlap | `python -m Agentic.specialists.overlap_audit --cc_csv chaos_and_clues/train.csv --cc_image_dir chaos_and_clues/Images --target_csv Annotated_data/train.csv Annotated_data/val.csv Annotated_data/test.csv --target_image_dir Annotated_data/Images` |
| Inspect | `python -m Agentic.perception.checkpoint_inspect <ckpt>` |
| Train one | `python -m Agentic.specialists.train_specialist --concept_name "<name>" --concept_kind {clue,chaos} --init_ckpt <phase1.ckpt> --cc_train_csv chaos_and_clues/train.csv --cc_image_dir chaos_and_clues/Images --cc_vector_dir chaos_and_clues/Vectors` |
| Eval (V0-V4) | `python -m Agentic.eval.run --val_csv ... --test_csv ... --checkpoint <phase3.ckpt> --specialist_dir Agentic/specialists/checkpoints --out_dir Agentic/eval/results/rules_only --no_llm` |
| Eval (V0-V5) | wire LLM via `Agentic.eval.run.run(..., llm=…)` — see §7 |
| View trace | `open Agentic/docs/trace_viewer.html` |
