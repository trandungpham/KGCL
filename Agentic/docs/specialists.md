# Binary specialists (`specialists/`)

Eleven single-concept binary classifiers — one per clue (9) and one
per chaos dimension (2). Each specialist sees only its own concept's
labels and has full head capacity for that concept.

## Backbone strategy (project default)

Per the README §6.4 plus the operator's choice:

1. **Initialise the encoder from a Phase 1 multi-task checkpoint.**
   Phase 1 was pretrained on the chaos_and_clues corpus, so the
   encoder already has C&C-aware features that the multi-task
   fine-tune did not consume.
2. **Train only the binary head on chaos_and_clues** (encoder frozen
   by default). One head per concept, focal BCE with per-specialist
   `pos_weight`.
3. **Optionally fine-tune on Annotated_data train.csv** for the same
   concept — head-only by default, `--unfreeze_all` to fine-tune the
   whole network.
4. **Temperature-scale** on a held-out C&C val portion (LBFGS over a
   single learnable temperature parameter).

Decorrelation from the multi-task model:

* Different head (binary vs 11-way multi-task).
* Different loss (focal vs the multi-task BCE + alignment cocktail).
* Different effective training distribution — even with the same
  starting encoder, the head sees only one concept's supervision.

## Training one specialist

```bash
python -m Agentic.specialists.train_specialist \
    --concept_name "Grey Blue Structures" --concept_kind clue \
    --init_ckpt CGCL/checkpoints/pretrain/convnext_base/best.ckpt \
    --cc_train_csv  chaos_and_clues/train.csv \
    --cc_image_dir  chaos_and_clues/Images \
    --cc_vector_dir chaos_and_clues/Vectors \
    --finetune_csv        Annotated_data/train.csv \
    --finetune_image_dir  Annotated_data/Images \
    --finetune_vector_dir Annotated_data/Vectors
```

Concept names match `CGCL.datasets.constants.CLUES_NAMES` (9) and
`CHAOS_LABELS` (2); integers (0-based) are also accepted. The trained
checkpoint lands at
`Agentic/specialists/checkpoints/<concept_slug>.ckpt` along with the
`SpecialistConfig` (backbone, out_indices, last_dim, temperature)
necessary to re-instantiate it.

## Loading the ensemble

```python
from Agentic.specialists import SpecialistEnsemble
ensemble = SpecialistEnsemble(ckpt_dir="Agentic/specialists/checkpoints")
preds = ensemble.predict_record("Annotated_data/Images/ISIC_0000287.jpg")
for p in preds:
    print(p.name, p.kind, p.prob, p.confidence)
```

Missing specialists (no `<concept_slug>.ckpt` in the directory) are
reported once and surface as `prob=nan, confidence=nan`; the gate
treats those cells as "agree" so the framework still runs.

## Overlap audit (§6.2)

```bash
python -m Agentic.specialists.overlap_audit \
    --cc_csv         chaos_and_clues/train.csv \
    --cc_image_dir   chaos_and_clues/Images \
    --target_csv     Annotated_data/train.csv Annotated_data/val.csv Annotated_data/test.csv \
    --target_image_dir Annotated_data/Images
```

Add `--content_check` for sha256 content-fingerprinting (slow but
catches the same-image-under-different-name case).
