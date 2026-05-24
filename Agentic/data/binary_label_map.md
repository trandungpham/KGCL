# Binary diagnosis label policy

This document fixes the policy that converts the dermatologist's
`diagnosis` annotation into the binary label consumed by the
perception model and the verification agent.

## Source labels in this repository

The 465-image `Annotated_data/` dataset (the train / val / test split
the perception layer was trained on) records `diagnosis` values
constrained to the binary pair below. This is the practical scope of
the framework today.

| Source value | Binary label | Index |
| ------------ | ------------ | ----- |
| `NV`  (melanocytic nevus)              | `benign`    | 0 |
| `MEL` (melanoma)                       | `malignant` | 1 |

The separate `chaos_and_clues/` corpus carries the same `NV` / `MEL`
labels but **is not used for diagnostic supervision** in this framework
— it is the retrieval index for the optional Stage A+D sanity check
(README §3.2). Its `diagnosis` column is therefore ignored when
building the retrieval index.

## Mapping rules (for forward compatibility)

If the corpus is later extended to the full 7-class ISIC vocabulary,
the following mapping applies. The four exception rules in Rosendahl
that depend on patient metadata (changing lesion, nodular small
lesion, head/neck site, acral parallel ridges) are **not** applied
here — they require fields this framework does not consume.

| ISIC 7-class | Binary label |
| ------------ | ------------ |
| `MEL`     melanoma                              | `malignant` |
| `BCC`     basal cell carcinoma                  | `malignant` |
| `AKIEC`/`AK` actinic keratosis / IEC            | `malignant` |
| `SCC`     squamous cell carcinoma               | `malignant` |
| `NV`      melanocytic nevus                     | `benign`    |
| `BKL`     benign keratosis (incl. SK)           | `benign`    |
| `DF`      dermatofibroma                        | `benign`    |
| `VASC`    vascular lesion                       | `benign`    |
| `UNK`     unknown / unmapped                    | drop        |

Reviewer notes worth surfacing in the paper:

* `AKIEC` is classified as malignant here because actinic keratosis
  lies on the precancerous-to-malignant continuum and ISIC labels are
  often combined.
* `BKL` includes seborrhoeic keratosis, which is benign but can mimic
  melanoma. Per-class error rates should be reported separately.
* `UNK` is unmapped on purpose — those rows must be dropped, not
  bucketed.

## Split integrity (§6.2)

The 465-image dataset is pre-split into `train / val / test` CSVs
inside `Annotated_data/`. The same files are consumed by the
perception layer and by the verification agent. Test images are
**never** seen during Phase 1 / Phase 2 / Phase 3 training of the
perception backbone. This is checked at runtime by
`Agentic.data.split_check` (see §6.4 of the README).

If multiple images per lesion exist in the corpus, the split is
expected to be lesion-grouped, not image-grouped. The
`Annotated_data/` CSVs in this repo are constructed accordingly; we do
**not** generate a new split, because doing so would move
originally-train images into the test fold and leak the trained
checkpoint.

Authoritative module: [Agentic/data/binary_label_map.py](binary_label_map.py).
