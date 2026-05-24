# Agentic Decision Layer for Dermoscopic Binary Classification

### *Hypothesis-Discriminative Retrieval over Calibrated Perception, Grounded in Chaos and Clues*

> A two-stage system for binary dermoscopic classification (benign vs.
> malignant). A multi-task perception backbone produces calibrated chaos,
> clue, and diagnostic outputs; an LLM agent performs hypothesis-driven
> retrieval over a labelled case index and combines retrieved evidence with
> perception outputs to produce a final calibrated prediction with optional
> abstention.

---

## 1. What this is

A research framework that combines:

- A **trained perception backbone** (Phase 1 → Phase 2 → Phase 3) that emits
  structured outputs: diagnostic logits, nine clue presence scores, chaos
  scores, per-concept calibrated confidences, and clue spatial heatmaps.
- A **retrieval index** over a labelled corpus, keyed by the backbone's
  pooled embedding.
- An **agentic decision layer** that consumes the perception record,
  performs multi-step hypothesis-discriminative retrieval, and produces the
  final binary prediction with an optional abstention flag.

The agent does **not** modify perception outputs. It reads them, retrieves
supporting and refuting evidence from labelled cases, and decides.

---

## 2. Scope and explicit non-goals

**This system is image-only.** Patient metadata (age, sex, anatomic site,
clinical history) is **not used** anywhere in the framework. The training
dataset's metadata is either incomplete or of unverified provenance, and
introducing it would create a confound that cannot be controlled in
evaluation. Any future extension that adds metadata must re-evaluate the
framework from scratch.

**This system is not:**

- A regulated medical device
- A diagnostic replacement
- A biopsy-skip tool
- Validated across Fitzpatrick skin types (the training corpus is known to
  underrepresent darker skin)

Histopathology remains the diagnostic gold standard. The treating clinician
is the diagnostic authority.

---

## 3. Architecture

```
                    ┌──────────────────────┐
                    │  Dermoscopic image   │
                    └──────────┬───────────┘
                               ▼
              ┌──────────────────────────────────┐
              │     Phase 3 Perception Model     │
              │  ──────────────────────────────  │
              │  • encoder  → pooled embedding   │
              │  • diagnosis_head  → P_A         │
              │  • clue_head + area  → 9 clues   │
              │  • chaos_head  → 2 chaos dims    │
              │  • auxiliary_layer  → confidences│
              └──────────────────┬───────────────┘
                                 │
                                 ▼
                ┌─────────────────────────────────┐
                │     Perception Record (JSON)    │
                │  {diag_probs, clues[], chaos,   │
                │   confidences, embedding}       │
                └─────────────────┬───────────────┘
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        ▼                         ▼                         ▼
┌───────────────┐         ┌──────────────┐         ┌─────────────────┐
│ FAISS index   │◄────────│   LLM Agent  │────────►│ Algorithm logic │
│  (embeddings, │         │   Loop       │         │ (Rosendahl-     │
│   labels)     │         │              │         │  inspired prior)│
└───────────────┘         └──────┬───────┘         └─────────────────┘
                                 ▼
                ┌──────────────────────────────────┐
                │  Final Output                    │
                │  • binary prediction (B / M)     │
                │  • calibrated score              │
                │  • abstain flag                  │
                │  • structured reasoning trace    │
                └──────────────────────────────────┘
```

### 3.1 Perception layer (frozen at inference)

A `MultiTaskNet` instance loaded from a Phase 3 (`AuxiliaryCalibrationModule`)
checkpoint. Inference yields a single dict per image:

| Field                | Shape         | Source                                                               |
| -------------------- | ------------- | -------------------------------------------------------------------- |
| `pooled`           | `[D]`       | encoder, global-pooled                                               |
| `diagnosis_logits` | `[2]`       | `diagnosis_head` over `[pooled, clue_area_pooled, chaos_logits]` |
| `clue_logits`      | `[9]`       | `clue_head` + spatial readout                                      |
| `clue_area_logits` | `[9, H, W]` | `clue_area_head`, upsampled                                        |
| `chaos_logits`     | `[2]`       | `chaos_head`                                                       |
| `clue_confidence`  | `[9]`       | `auxiliary_layer` (Phase 3 calibrated)                             |
| `chaos_confidence` | `[2]`       | `auxiliary_layer` (Phase 3 calibrated)                             |

Thresholds (`clue_thresholds`, persisted in the Phase 2 checkpoint and
inherited) are applied to convert logits to booleans where required by the
algorithm logic.

### 3.2 Retrieval index

A FAISS index built once over the labelled training corpus:

- **Key**: `pooled` embedding (L2-normalised)
- **Value**: `{case_id, diagnosis_label, clue_presence_vector, chaos_vector, embedding}`

The index supports two query modes:

- **Pure similarity**: top-*k* by embedding distance
- **Conditional**: top-*k* by embedding distance, filtered or reranked by
  clue/chaos presence constraints

No patient metadata is stored in the index.

### 3.3 Agent loop

A fixed-budget multi-step loop. All decisions are LLM-driven; all retrieval
and aggregation is deterministic.

```
1. INGEST perception record.
   Convert tensors to a structured JSON record.

2. HYPOTHESIS FORMATION (LLM decision)
   Given P_A, top-1 hypothesis is the leading diagnostic class.
   Form a 2-element hypothesis set H = {benign, malignant}.
   For binary task, both hypotheses are always evaluated; the
   agent's job is to weight evidence between them.

3. DISCRIMINATIVE RETRIEVAL (LLM → tool call)
   The LLM selects retrieval filters from a typed schema:
     • which high-confidence clues to constrain on
     • whether to enforce chaos.present
     • k value (capped at 50)
   Executes retrieve(pooled, filters, k) → labelled cases.

4. EVIDENCE ASSESSMENT (LLM decision)
   Inspect retrieved label distribution. Decide:
     • sufficient evidence  →  step 6
     • ambiguous / non-discriminating  →  step 5

5. ADVERSARIAL PROBE (LLM → tool call, optional)
   One targeted retrieval seeking cases that would refute the
   leading hypothesis. Max one probe; max two iterations total.

6. AGGREGATION (deterministic)
   Combine:
     • P_A from diagnosis_head
     • retrieved-case label distribution (similarity-weighted)
     • confidence-weighted clue/chaos evidence
   Produce final score s ∈ [0, 1].

7. ABSTENTION CHECK (deterministic, threshold-gated)
   If max(s, 1-s) < τ_abstain  OR  perception confidences are
   jointly below τ_conf  OR  retrieval disagreement is high,
   emit abstain=True.

8. TRACE EMISSION
   Structured JSON of every decision, query, and retrieval result.
```

The hypothesis space, retrieval schema, k values, and iteration budget are
**typed and bounded**. The LLM never emits free-form text reaching tools.
Schema violations terminate the loop with a deterministic fallback to
`sign(P_A)` and `abstain=True`.

### 3.4 What the agent does NOT do

- Does not modify any perception output
- Does not pick numerical thresholds (set at calibration time)
- Does not perform arithmetic on probabilities (deterministic aggregator does)
- Does not use patient metadata (none is provided)
- Does not run indefinitely (hard iteration cap)
- Does not produce free-form clinical text in the final output

---

## 4. Rosendahl-inspired algorithm encoding

The agent uses a simplified Rosendahl-derived prior in the aggregator, **not**
the full algorithm. Since this is binary classification on a corpus without
verified site or change information, the four Rosendahl exception rules
(changing lesion, nodular small lesion, head/neck with circles/grey, acral
parallel ridges) **cannot be applied** — they all require metadata the
framework explicitly excludes.

What remains:

- **Chaos present + ≥1 clue → malignancy weight increased**
- **No chaos OR chaos without clues → benign weight increased**
- **Confidence-weighted**: low-confidence clues contribute less

This is encoded in the deterministic aggregator (step 6 above), not in the
LLM prompt. The LLM does not "apply Rosendahl"; it selects what to retrieve.

---

## 5. Evaluation

### 5.1 Primary metrics

- Malignancy sensitivity at 80%, 90%, 95% specificity
- AUROC, AUPRC for malignant class
- Balanced accuracy
- Expected Calibration Error (ECE)
- Selective accuracy vs. coverage curve (when abstention enabled)

### 5.2 Baselines (in order of increasing complexity)

1. **B1 — Diagnosis head only.** `argmax(P_A)`. The Phase 3 model unchanged.
2. **B2 — Logistic regression fusion.** Train logistic regression on
   `[P_A, clue_probs, chaos_probs, clue_confs, chaos_confs]` → binary label.
3. **B3 — Gradient-boosted tree fusion.** Same inputs as B2, XGBoost.
4. **B4 — Learned MLP gating.** Small MLP, same inputs as B2.
5. **B5 — Naive kNN retrieval.** Top-k by embedding, uniform-vote aggregation.
6. **B6 — Single-shot LLM.** LLM reads perception record, makes one
   retrieval call, decides. No loop.
7. **B7 — Full agentic loop.** The proposed system.

**Falsification criterion**: if B7 does not exceed both B4 and B6 on
malignancy sensitivity at 90% specificity *and* selective accuracy at 80%
coverage, the agentic framing is not justified by the data. Report the
result either way.

### 5.3 What we explicitly do NOT claim

- Cross-skin-tone generalization (the corpus underrepresents darker skin)
- Performance on non-pigmented lesions
- Performance on poor-quality images (no quality head trained)
- Improvement under distribution shift to other dermoscope cameras

---

## 6. Implementation checklist

### 6.1 Perception layer — already done in your codebase

- [X] Phase 1: encoder pretraining on clue + chaos targets
- [X] Phase 2: diagnosis fine-tuning with concept-head regularisation
- [X] Phase 3: auxiliary-layer calibration (frozen backbone + heads)
- [X] Per-concept thresholds tuned on validation set
- [X] Brier and calibration-gap metrics for confidence quality

### 6.2 Test dataset adaptation

- [X] Convert the 7-class test labels to binary (benign vs. malignant).
  Recommended mapping:
  - **Malignant**: `mel`, `bcc`, `akiec`
  - **Benign**: `nv`, `bkl`, `df`, `vasc`
  *(Document this choice prominently — `akiec` and `bkl` are debatable
  and reviewers will ask.)*
- [X] Apply lesion-grouped train/test split (NOT random per-image)
  — `data/lesion_split.py`
- [X] Verify no images from the test split were seen during any
  pretraining or Phase 1/2/3 stage — `data/leakage_check.py`
- [X] Report pathology-confirmed subset performance separately from
  consensus-labelled subset — `data/pathology_subset.py` + `eval/run.py`

### 6.3 Expose perception outputs for the agent

- [X] Modify `MultiTaskNet.forward()` to also return `pooled` in the output
  dict — patched in `CGCL/models/cgcl/multitask_module.py`
- [X] Write `perception_to_record(outputs, clue_thresholds) → dict` that
  converts tensor outputs to the JSON record consumed by the agent
  — `perception/inference.py`
- [X] Add a `predict_record(image_path)` convenience function on the
  Phase 3 module that returns the JSON record for one image
  — `perception/inference.py` (and the batched `PerceptionModel.predict_batch`)

### 6.4 Build the retrieval index

- [X] Run Phase 3 model in eval mode over the indexable corpus
  (training split only — never include test images) — `retrieval/build_index.py`
- [X] L2-normalise pooled embeddings — done in `perception_to_record`
- [X] Build FAISS index (`IndexFlatIP` ≤ 50k rows, `IndexHNSWFlat` above)
  — `retrieval/build_index.py`
- [X] Store sidecar metadata: `{case_id, label, clue_presence, chaos_presence, embedding}`
  — `retrieval/index/sidecar.parquet`, no patient metadata
- [X] Sanity check: nearest neighbour of an indexed sample is itself
  — `sanity_check_self_neighbour()` in `retrieval/build_index.py`

### 6.5 Implement deterministic tools

- [X] `retrieve(embedding, filters, k) → list[case]` — `retrieval/retrieve.py`
  - Modes: pure | filter | rerank
  - Returns `RetrievedCase` objects with similarity + rerank scores
- [X] `aggregate(perception, retrieved_cases) → score` — `agent/aggregator.py`
  - Similarity-temperature-weighted vote over labels
  - Linear blend with `P_A` and Rosendahl-inspired prior
- [X] `abstain_check(score, perception, retrieved) → bool` — `agent/abstain.py`
  - `max(score, 1-score)` margin, joint confidence floor, retrieval entropy ceiling

### 6.6 Define agent schema and prompt

- [X] JSON schema for the LLM's tool calls — `agent/schema.py`
  (`HypothesisFormation`, `RetrievalQueryCall`, `EvidenceAssessment`, `Stop`)
- [X] System prompt — `agent/prompt.py`
  - Lists the typed actions, forbids free-form output reaching tools,
    forbids demographic keys, caps iteration count
- [X] Schema validation before dispatch in `agent/loop.py`;
  schema violation → fallback `sign(P_A)` + `abstain=True`

### 6.7 Implement agent loop

- [X] `AgentLoop.run(perception_record) → AgentDecision` — `agent/loop.py`
- [X] Hard iteration cap (N ≤ 3, configurable via `LoopConfig.max_iterations`)
- [X] Deterministic stop conditions (label-entropy convergence,
  iteration cap, single refute probe)
- [X] Structured trace emission per step — `agent/trace.py`
- [X] Fallback path on any error → `sign(P_A)` + `abstain=True`

### 6.8 Calibrate the aggregator

- [X] Validation-set grid search for `α`, `β`, `τ_abstain`, `τ_conf`,
  `τ_entropy` — `eval/calibrate_aggregator.py`
- [X] ECE constraint enforced as a hard floor in the selection objective
  (default `ECE ≤ 0.10`); ECE recomputed in the evaluation runner.

### 6.9 Baselines

- [X] B1-B7 as separate entry points — `eval/baselines.py`
- [X] Identical `PerceptionRecord` dump fed to every baseline (cached by
  `eval/run.encode_records`)
- [X] Stratified bootstrap CIs (≥1000 resamples) on every metric
  — `eval/metrics.bootstrap_metric`

### 6.10 Evaluation

- [X] Primary metrics on the binary test set — `eval/run.py`
- [X] Pathology-confirmed subset reported separately (`mark_pathology`)
- [X] Per-source-class breakdown (`per_class_breakdown`)
- [X] Selective accuracy / coverage curve B7 vs B4 (`selective_accuracy_curve`)
- [X] B7 ablations: retrieval disabled, confidence-gating disabled, random-policy LLM
- [X] Per-decision-step traces via `AgentLoop` `trace_dir`

### 6.11 Documentation

- [X] Per-component READMEs — `docs/perception.md`, `docs/retrieval.md`, `docs/agent.md`
- [X] Reproducibility: `agent/seed.py` seeds python/numpy/torch/faiss;
  `retrieval/index/manifest.json` versions the index alongside its
  source checkpoint (sha256)
- [X] Decision-trace viewer — `docs/trace_viewer.html` (drag-and-drop a
  `*.trace.json` produced by `AgentLoop`)

---

## 7. Repository layout (proposed)

```
.
├── perception/
│   ├── multitask.py            # MultiTaskNet, PretrainModule, FinetuneModule,
│   │                           # AuxiliaryCalibrationModule (existing)
│   ├── inference.py            # predict_record(), perception_to_record()
│   └── checkpoints/
│       └── phase3_best.ckpt
├── retrieval/
│   ├── build_index.py          # Encode corpus, build FAISS index
│   ├── retrieve.py             # retrieve() tool implementation
│   └── index/
│       ├── faiss.index
│       └── sidecar.parquet     # case_id, label, clue_vec, chaos_vec
├── agent/
│   ├── schema.py               # Pydantic models for tool I/O
│   ├── prompt.py               # System prompt
│   ├── loop.py                 # AgentLoop.run()
│   ├── aggregator.py           # Deterministic score combination
│   └── trace.py                # Trace serialization
├── eval/
│   ├── baselines.py            # B1–B7 entry points
│   ├── metrics.py              # Sensitivity@Spec, AUROC, ECE, selective acc
│   └── run.py                  # End-to-end evaluation runner
├── data/
│   ├── binary_label_map.py     # 7-class → binary mapping (documented)
│   └── splits/
│       └── lesion_grouped/     # Train/val/test by lesion ID
└── README.md
```

---

## 8. Requirements

- Python 3.10+
- PyTorch 2.x, PyTorch Lightning, timm
- faiss-cpu (or faiss-gpu for large corpora)
- An LLM with reliable JSON-mode tool calling
  (Claude, GPT-4o-class, or equivalent open-weight)
- pydantic (schema validation)
- torchmetrics

---

## 9. Known limitations

1. **Binary collapse loses information.** Mapping 7 classes to benign /
   malignant aggregates clinically distinct conditions. Per-class error
   breakdown is essential.
2. **No quality head.** The framework assumes input images are usable. Poor
   focus, glare, or framing will degrade silently. Adding a quality head
   (a Phase 1.5 fine-tune) is the recommended next step.
3. **No SK pattern override.** Rosendahl's algorithm allows an unequivocal
   SK pattern to override chaos+clues. This framework does not implement
   that override; SK lesions are absorbed into the benign class but the
   override pathway is absent. Pigmented melanomas mimicking SK are the
   most concerning failure mode.
4. **No exception rules.** The four Rosendahl exception rules require
   metadata (site, size, change, age) the framework does not use. Cases
   that would trigger an exception in clinical practice get no special
   handling here.
5. **Retrieval corpus is the same distribution as test.** If the corpus and
   test set come from related sources (HAM10000 / ISIC), retrieval may be
   over-optimistic vs. real-world deployment.
6. **Calibration is in-distribution.** Phase 3 calibration is meaningful on
   data resembling the training distribution. Shift will degrade it
   silently.

---

## 10. Disclaimer

This software is a research artefact. It is **not** a medical device, has
not been approved by any regulatory authority, and must not be used as a
substitute for clinical diagnosis or histopathology. The treating clinician
is the diagnostic authority in all cases.

---

## 11. Citation

> Rosendahl C, Cameron A, McColl I, Wilkinson D. Dermatoscopy in routine
> practice — 'chaos and clues'. *Aust Fam Physician* 2012; 41: 482–7.

> Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large
> collection of multi-source dermatoscopic images of common pigmented skin
> lesions. *Sci Data* 2018; 5: 180161.
