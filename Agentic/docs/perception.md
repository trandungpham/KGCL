# Perception adapter (`perception/`)

Loads the Phase 2 (`FinetuneModule`) checkpoint and emits a typed
`PerceptionRecord` per image. The adjudicator and the gate read from
this record; raw tensors and images stay inside this module.

## What `PerceptionRecord` exposes

* `clues: List[CluePrediction]`, `chaos: List[ChaosPrediction]`
* For the gate / ensemble: `concept_names()`, `p_multi_vector()`,
  `conf_multi_vector()`, `is_present_vector()`, `num_concepts` —
  the 11-concept view (clues followed by chaos in fixed order).
* `diag_label`, `diag_prob_benign`, `diag_prob_malignant`,
  `diag_margin`.
* `embedding`, `embedding_dim` — L2-normalised pooled features.
* `joint_min_confidence`, `joint_mean_confidence`,
  `chaos_any_present`, `clue_count_present` — aggregate signals.

Per-concept confidence is the deterministic sigmoid margin
`max(p, 1-p)` — no learned confidence module.

## Architecture auto-detection

The loader uses `checkpoint_inspect.inspect_checkpoint` to recover
backbone / `out_indices` / `num_clues` / `num_chaos` / `img_size`
straight from the saved state dict. Detection covers ConvNeXt, Swin,
ResNet, EfficientNet, ViT, DeiT3, BEiT, EVA02 — no `--backbone_name`
required on the CLI.

```bash
python -m Agentic.perception.checkpoint_inspect \
    CGCL/checkpoints/finetune/convnext_base/best.ckpt
```

Add `--debug` to dump head/encoder state-dict keys when a load fails.

## API

```python
from Agentic.perception import predict_record, PerceptionModel
record = predict_record(
    image_path="Annotated_data/Images/ISIC_0000287.jpg",
    checkpoint="CGCL/checkpoints/finetune/convnext_base/best.ckpt",
)
print(record.concept_names())
print(record.p_multi_vector())
print(record.diag_label, record.diag_prob_malignant)
```

For batch evaluation, use `PerceptionModel.predict_batch(paths)` once
and feed the records into the runner.

## Required CGCL patch

`MultiTaskNet.forward()` returns `pooled` in its output dict — already
done in `CGCL/models/cgcl/multitask_module.py`. The verifier relies on
that field for the optional retrieval / embedding-keyed comparisons.
