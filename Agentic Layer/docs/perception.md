# Perception adapter (`perception/`)

The perception adapter takes a Phase 3 (`AuxiliaryCalibrationModule`)
checkpoint and emits a strongly-typed JSON record per image. The agent
never sees raw tensors and never touches the model.

## Entry points

| Symbol | What it does |
| ------ | ------------ |
| `PerceptionModel(checkpoint, backbone_name=…)` | Load the model and hold it in memory. Call `.predict(image_path)` once per image, or `.predict_batch(paths)` for batch inference. |
| `perception_to_record(outputs, …)` | Stateless converter from a `MultiTaskNet` output dict to a `PerceptionRecord`. Used inside `predict`; exported so unit tests can feed in synthetic tensors. |
| `predict_record(image_path, checkpoint)` | One-shot convenience: load the model, run one image, drop the model. For batch evaluation use `PerceptionModel` directly. |

## The record

```python
@dataclass
class PerceptionRecord:
    image_id: str
    diag_probs:  list[float]          # [P_benign, P_malignant]
    diag_label:  str
    diag_margin: float

    clue_names:        list[str]
    clue_probs:        list[float]
    clue_present:      list[bool]     # post-threshold
    clue_thresholds:   list[float]    # per-clue threshold from Phase 2 calibration
    clue_confidence:   list[float]    # Phase 3 PerConceptAuxiliaryHub output
    clue_area_sums:    list[float]    # spatial-mass per clue in [0, 1]

    chaos_names:       list[str]
    chaos_probs:       list[float]
    chaos_present:     list[bool]
    chaos_confidence:  list[float]

    chaos_any_present:    bool
    clue_count_present:   int
    joint_min_confidence: float
    joint_mean_confidence: float

    embedding:     list[float]        # L2-normalised pooled embedding
    embedding_dim: int

    meta: dict[str, object]           # provenance — never read by the agent
```

The record is JSON-serialisable. Round-trip via
`PerceptionRecord.from_json(record.to_json())`.

## Required upstream change

`MultiTaskNet.forward()` was patched to also return the pooled embedding
under the key `pooled`. This is the only edit outside the
`Agentic Layer/` directory; everything else (and every new file) lives
inside it.

## Threshold provenance

`clue_thresholds` is inherited from the Phase 2 checkpoint
(`FinetuneModule.clue_thresholds`) when it's present, and from
`MultiTaskNet.clue_thresholds` otherwise; the constructor accepts an
override for evaluation.
