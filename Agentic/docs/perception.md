# Perception adapter (`perception/`)

Loads a Phase 3 (`AuxiliaryCalibrationModule`) checkpoint and emits a
typed `PerceptionRecord` per image. The verification agent never sees
the image or raw tensors — only this JSON record.

## Modules

| Module | Role |
| ------ | ---- |
| `record.py`              | `PerceptionRecord`, `CluePrediction`, `ChaosPrediction` dataclasses. JSON round-trippable. |
| `inference.py`           | `PerceptionModel` (loader) + `predict_record()` / `predict_batch()` + the stateless `perception_to_record()` converter. |
| `checkpoint_inspect.py`  | Auto-detects backbone / out_indices / num_aux_agents / aux_agent_hidden_dim from the saved state dict, so any of the 5 trained backbones loads without `--backbone_name`. |

## Detection coverage

The inspector handles ConvNeXt, Swin, ResNet, EfficientNet, ViT, DeiT3,
BEiT, and EVA02. It probes `timm.create_model(features_only=True)`
candidates within the detected family until the constructed feature
stage's channel count matches the value recovered from `clue_head`'s
weight, so checkpoints saved with non-default `out_indices` also load.

## Pre-requisite: `MultiTaskNet.forward()` must return `pooled`

The Agentic verifier consumes `pooled` (the encoder's globally-pooled
features) for the optional retrieval sanity check. The CGCL trainer
already includes this in its output dict; if you're on an older version,
add `"pooled": pooled` to the return dict of
`Model/CGCL/models/cgcl/multitask_module.py::MultiTaskNet.forward()`.

## Quick start

```python
from Agentic.perception import predict_record
record = predict_record(
    image_path="Annotated_data/Images/ISIC_0000287.jpg",
    checkpoint="CGCL/checkpoints/calibrate/convnext_base/best.ckpt",
)
print(record.fired_clue_names())
print(record.diag_label, record.diag_prob_malignant)
```

CLI:

```bash
python -m Agentic.perception.checkpoint_inspect \
    CGCL/checkpoints/calibrate/convnext_base/best.ckpt
```
