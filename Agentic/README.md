# LLM Verification Layer for Dermoscopic Chaos & Clues

### *Cross-Clue Consistency and Algorithm Coherence as Auditable Post-Hoc Checks*

> A verification layer that audits a perception model's chaos and clues
> predictions for internal consistency. The perception model is unchanged.
> The LLM agent reads structured perception outputs and flags individual
> clue predictions that violate dermatology priors or fail to cohere with
> the model's own diagnostic output. The output is a *verified perception
> record* with per-clue confirmation/flag/downgrade status and a structured
> rationale.

---

## 1. What this is

A two-stage system for auditable dermoscopic feature assessment:

1. A **frozen perception model** (Phase 3 multi-task net) that emits
   structured outputs per image: diagnostic logits, nine clue presence
   scores, chaos scores, per-concept calibrated confidences, and clue
   spatial heatmaps.
2. A **verification agent** that reads the perception record and applies
   two classes of check:
   - **(A) Cross-clue consistency** — pairwise compatibility, site-specific
     exclusions, mutually exclusive feature patterns.
   - **(D) Algorithm-level coherence** — does the diagnostic output cohere
     with the C&C evidence under a Rosendahl-derived prior?

The agent emits a verified perception record: each clue prediction is
labelled *confirmed*, *flagged*, or *downgraded*, with a rationale.

The agent does **not** modify diagnosis. It does **not** re-perceive the
image. It does **not** use patient metadata. It applies textbook priors to
the model's own structured outputs.

---

## 2. Scope and explicit non-goals

**This system is image-only and metadata-free.** No age, sex, anatomic site,
or clinical history is used anywhere. The available metadata is incomplete
and of unverified provenance, and excluding it removes a confound that would
otherwise be difficult to control in evaluation.

**This system does not improve diagnosis.** Earlier framings attempted that
and were not feasible — the perception network's diagnosis head already
fuses image features with C&C predictions, leaving no room for downstream
diagnostic improvement. This framework instead targets the *auditability* of
the perception layer, which is independently valuable.

**This system is not:**
- A regulated medical device
- A diagnostic replacement
- A standalone classifier
- Validated across Fitzpatrick skin types

Histopathology remains the diagnostic gold standard. The treating clinician
is the diagnostic authority.

---

## 3. Architecture

```
        ┌──────────────────────┐
        │  Dermoscopic image   │
        └──────────┬───────────┘
                   ▼
   ┌──────────────────────────────┐
   │   Phase 3 Perception Model   │  (frozen)
   │   • encoder → pooled         │
   │   • diagnosis_head → P_diag  │
   │   • clue_head → 9 clues      │
   │   • chaos_head → 2 chaos     │
   │   • auxiliary_layer → conf   │
   └──────────────┬───────────────┘
                  ▼
   ┌──────────────────────────────┐
   │   Perception Record (JSON)   │
   └──────────────┬───────────────┘
                  │
        ┌─────────┴──────────────┐
        ▼                        ▼
┌───────────────┐      ┌──────────────────────────┐
│ Retrieval     │◄─────│   LLM Verification Agent │
│ index (FAISS) │      │                          │
│ over labelled │      │  Stage A: cross-clue     │
│ C&C corpus    │      │           consistency    │
└───────────────┘      │  Stage D: algorithm      │
                       │           coherence      │
                       │  Optional: retrieval     │
                       │           sanity check   │
                       └────────────┬─────────────┘
                                    ▼
                ┌──────────────────────────────────┐
                │   Verified Perception Record     │
                │   • per-clue status:             │
                │     confirmed / flagged /        │
                │     downgraded                   │
                │   • adjusted confidences         │
                │   • structured rationale         │
                │   • abstain flag (case-level)    │
                └──────────────────────────────────┘
```

### 3.1 Perception layer (frozen)

Loaded from a Phase 3 (`AuxiliaryCalibrationModule`) checkpoint. Inference
returns per image:

| Field | Shape | Notes |
|---|---|---|
| `pooled` | `[D]` | Encoder global-pooled features — used for retrieval |
| `diagnosis_logits` | `[2]` | Binary diagnosis (benign vs malignant) |
| `clue_logits` | `[9]` | Pre-threshold scores for 9 clues |
| `clue_area_logits` | `[9, H, W]` | Spatial heatmaps |
| `chaos_logits` | `[2]` | Two chaos dimensions (structure / colour) |
| `clue_confidence` | `[9]` | Phase-3-calibrated per-clue confidence |
| `chaos_confidence` | `[2]` | Phase-3-calibrated per-chaos confidence |

Per-clue thresholds from the Phase 2 checkpoint are applied to convert
logits to booleans where the agent requires them.

### 3.2 Retrieval index over the labelled C&C corpus

A FAISS index built once over the annotated C&C dataset (separate from the
465-image training/val/test corpus). Used by the optional retrieval-based
sanity check, not by the core A+D verification.

- **Key**: `pooled` embedding (L2-normalised)
- **Value**: `{case_id, clue_presence[9], chaos_presence[2], embedding}`

No diagnosis label, no patient metadata is stored.

### 3.3 Verification agent

The agent operates on the perception record. It is a fixed-step pipeline,
not an open-ended loop. All LLM outputs are validated against a JSON schema
before becoming part of the verified record.

**Stage A — Cross-clue consistency.**
The LLM evaluates the predicted clue set against a textbook prior over
pairwise compatibilities and exclusions. Concretely, for each fired clue
with non-trivial confidence:
- Does it co-occur plausibly with the other fired clues?
- Does the presence of clue X imply the absence of clue Y in this lesion type?
- Is the fired clue mutually exclusive with another fired clue?

Output per clue: `{status: confirmed | flagged, rationale: str}`.

**Stage D — Algorithm coherence.**
The LLM evaluates whether the perception outputs cohere under a
Rosendahl-derived prior:
- Chaos present + ≥1 clue + diagnosis = malignant → coherent
- Chaos absent + 0 clues + diagnosis = benign → coherent
- Chaos absent + 0 clues + diagnosis = malignant → incoherent; flag
- Chaos present + ≥3 high-confidence clues + diagnosis = benign → incoherent; flag

Output: `{coherent: bool, primary_anomaly: str | null, rationale: str}`.

**Optional retrieval sanity check.**
For each clue that survived Stage A and D as *confirmed*, retrieve the
*k* nearest neighbours from the C&C corpus that share that clue's
annotation. If the input embedding is far (above a tuned threshold) from
the centroid of those neighbours, downgrade the clue status to *flagged*.
This step is deterministic and uses no LLM.

**Aggregation.**
- Each clue prediction inherits its Stage A status.
- Stage D anomalies flag the case at the case level (not per-clue) and
  trigger an abstention recommendation.
- Adjusted confidence per clue: `confirmed → raw_confidence`,
  `flagged → 0.5 * raw_confidence`, `downgraded → 0.25 * raw_confidence`.
- Case-level abstention: triggered by Stage D anomaly OR ≥3 flagged clues
  OR joint confidence floor breach.

### 3.4 What the agent does NOT do

- Does not see the image (only the perception record)
- Does not modify diagnosis_logits
- Does not modify clue_logits or chaos_logits (only attaches status tags
  and adjusted confidence)
- Does not use patient metadata
- Does not perform retrieval reasoning (retrieval is a deterministic step)
- Does not produce free-form clinical text
- Does not run unbounded loops (fixed-step pipeline)

---

## 4. What "verification" buys you

The framework's claims are about *perception quality and auditability*, not
about classification accuracy:

1. **Per-clue F1 improvement on flagged cases.** Among predictions the agent
   flags, the false-positive rate for that clue should exceed the baseline
   false-positive rate. Equivalently: agent flags should correlate with
   actual perception errors.

2. **Calibration improvement.** ECE on adjusted clue confidences (after
   verification) should be lower than ECE on raw confidences.

3. **Selective F1 improvement.** When the case-level abstain flag is on,
   F1 on retained cases (clue-level and diagnosis-level) should rise.

4. **Audit trace utility.** Every flagged prediction has a structured
   rationale that a clinician can inspect in seconds.

Diagnosis-level metrics are reported for completeness but are **not the
headline claim**.

---

## 5. Evaluation plan

### 5.1 Dataset

The 465-image dataset, pre-split into train/val/test, with 20% (≈93 images)
in test. Each image has:
- Binary diagnosis label
- 9 clue annotations (presence / absence)
- 2 chaos annotations

Perception model (Phase 1/2/3) is trained on the train split and calibrated
on the val split. Verification agent is developed and tuned on the val
split. **The test split is touched exactly once, at the end.**

The separate labelled C&C corpus is used **only** as the retrieval index
(Section 3.2). No images from it appear in the 465-image train/val/test
split. This must be verified — see checklist 6.4.

### 5.2 Primary metrics (clue / chaos perception)

All metrics computed on the 93-image test split.

- **Per-clue F1**: raw vs. confirmed-only (i.e., excluding flagged
  predictions). Report per-clue and macro-averaged.
- **Flag precision**: of the clue predictions the agent flagged, what
  fraction were actually wrong? Compare against random-flag baseline at
  matched flag rate.
- **Flag recall**: of the actually-wrong clue predictions, what fraction
  did the agent flag?
- **ECE before vs. after** confidence adjustment.
- **Brier score before vs. after** confidence adjustment.
- **Selective clue F1 vs. coverage** curve.

### 5.3 Secondary metrics (algorithm coherence)

- **Stage D flag rate**: fraction of test cases flagged at the case level.
- **Stage D flag precision**: among case-level flags, fraction where the
  diagnosis prediction was wrong.
- **Selective diagnostic F1**: F1 on cases not flagged by Stage D.

### 5.4 Reported but not headline

- Raw diagnostic accuracy / AUROC on the binary task (provided by the
  perception model; agent does not change this).

### 5.5 Baselines

Each baseline produces the same output schema as the full agent (per-clue
status, adjusted confidence, case-level abstain), but uses different logic.

| ID | Baseline | What it tests |
|---|---|---|
| V0 | No verification | Raw perception, no flagging |
| V1 | Confidence threshold flagging | Flag iff confidence < τ (tuned on val) |
| V2 | Static rule table (Stage A only) | Hand-written pairwise compatibility table, no LLM |
| V3 | Static rule table (A + D) | V2 + hand-written algorithm coherence rules |
| V4 | LLM Stage A only | LLM cross-clue check, no algorithm coherence |
| V5 | LLM Stage D only | Algorithm coherence check, no cross-clue |
| V6 | Full agent (A + D) | The proposed system |
| V7 | Full agent + retrieval sanity check | V6 + Section 3.3 retrieval step |

**Falsification criterion**: V6 must exceed V3 (the rule-based baseline) on
flag precision *and* on adjusted-ECE, with bootstrap CIs that exclude zero.
If V3 ≈ V6, the LLM is not earning its place — report the negative result.

### 5.6 Statistical reporting

- Stratified bootstrapping (≥1000 resamples), separately within each clue
  for per-clue metrics
- 95% CIs on every reported number
- Per-clue results reported individually (not just macro averages) — some
  clues have very few positives in 93 test images and aggregating hides this

### 5.7 Qualitative analysis

- Decision-trace viewer for every test case
- Manual review of the first 20 flagged cases by a domain reader
- Failure mode taxonomy: when the agent flags wrongly, why?

---

## 6. Implementation checklist

### 6.1 Perception layer (already done)
- [x] Phase 1: encoder pretraining on clue + chaos targets
- [x] Phase 2: diagnosis fine-tuning with concept-head regularisation
      and per-clue threshold tuning
- [x] Phase 3: auxiliary-layer calibration

### 6.2 Binary label and split
- [x] Confirm the 465-image dataset is already binary-labelled (NV / MEL
      only; see `data/binary_label_map.md`)
- [x] Confirm the 20% test split is held out — `data/split_check.py`
      audits cross-split and C&C-corpus disjointness
- [x] Verify split by lesion ID (not image ID) — `Annotated_data/`
      ships pre-split CSVs; we reuse them verbatim (regenerating would
      leak the trained checkpoint)
- [x] Document the binary label policy — `data/binary_label_map.md` +
      `data/binary_label_map.py`

### 6.3 Expose perception outputs for the agent
- [x] `MultiTaskNet.forward()` returns `pooled` in the output dict
      (already patched in `CGCL/models/cgcl/multitask_module.py`)
- [x] `perception_to_record(outputs, clue_thresholds, clue_names,
      chaos_names)` — `perception/inference.py`
- [x] `predict_record(image_path)` convenience — `perception/inference.py`
      (and the batched `PerceptionModel.predict_batch`)

### 6.4 Build the retrieval index from the labelled C&C corpus
- [x] Zero-overlap audit — `data/split_check.py --cc_corpus` AND
      `retrieval/build_index.py --exclude_csv …` (drops any C&C row
      whose id appears in the 465-image splits)
- [x] Phase 3 encoding pass — `retrieval/build_index.encode_corpus`
- [x] L2-normalised pooled embeddings — done in
      `perception_to_record`
- [x] FAISS index — `IndexFlatIP` below 50k rows, `IndexHNSWFlat`
      above (`retrieval/build_index.write_index`)
- [x] Sidecar parquet `{case_id, clue_present, chaos_present, embedding}`
      — **no diagnosis label** by policy
- [x] Self-neighbour sanity check —
      `retrieval/build_index.sanity_check_self_neighbour`

### 6.5 Define the verification schema
- [x] Pydantic models — `agent/schema.py`:
      `CluePredictionInput`, `ChaosPredictionInput`,
      `PerceptionRecordSchema`, `ClueVerificationOutput`,
      `CoherenceVerificationOutput`, `VerifiedRecord`, `VerifiedClue`
- [x] Schema validation on every LLM output in `agent/verifier.py`;
      schema-violation or JSON-parse error -> V0 fallback for that
      case, error captured in the trace, `VerifiedRecord.fallback=True`

### 6.6 Write Stage A (cross-clue consistency)
- [x] System prompt enumerating the 9 clues + textbook descriptions
      — `agent/prompts/stage_a.txt`
- [x] Pairwise compatibility prior in the prompt
- [x] Strict JSON output schema (`ClueVerificationOutput`)
- [x] Forbid reference to demographics — validator rejects rationales
      containing age / sex / site / skin type / Fitzpatrick / ethnicity
- [ ] Few-shot examples (≤3) drawn from the val split — leave for the
      tuning pass on val (§6.10)
- [x] Single LLM call per case (no loop)

### 6.7 Write Stage D (algorithm coherence)
- [x] System prompt encoding the Rosendahl-derived coherence rules
      — `agent/prompts/stage_d.txt`
- [x] Strict JSON output schema (`CoherenceVerificationOutput`)
- [x] Single LLM call per case
- [x] LLM cannot modify any field; output is annotation only
      (aggregator owns all field mutation)

### 6.8 Implement deterministic components
- [x] `aggregate_verification(perception, stage_a, stage_d) → VerifiedRecord`
      — `agent/aggregator.py`
- [x] Confidence adjustment policy (1.0× / 0.5× / 0.25× per Stage A status)
- [x] Case-level abstain logic (Stage D incoherent OR ≥3 flagged clues
      OR joint confidence floor breach)
- [x] Retrieval sanity check — `baselines/v7_llm_full_plus_retrieval.py`

### 6.9 Write the rule-based baselines (V2, V3)
- [x] V2 pairwise compatibility table — `baselines/v2_rule_stage_a.py`
- [x] V3 hand-coded coherence rules — `baselines/v3_rule_stage_a_and_d.py`
- [x] V0 no-op, V1 confidence threshold — `baselines/v0_noop.py`,
      `baselines/v1_confidence_threshold.py`
- [x] V4-V7 LLM variants — `baselines/v{4,5,6,7}_*.py`

### 6.10 Develop and tune on val split
- [x] Tuning entry point — `eval/run.py` reads `--test_csv`; point it at
      `Annotated_data/val.csv` for the val-only sweep
- [x] Matched-coverage flag-rate comparison enabled by
      `selective_clue_f1_curve` in `eval/metrics.py`
- [ ] Iterate prompts on val examples (manual, prompt files under
      `agent/prompts/`) — do not look at test
- [ ] Final hyperparameters frozen before test (operator action)

### 6.11 Run the test evaluation (once)
- [x] All variants V0-V7 — `eval/run.py` (V4-V7 active when an LLM is
      passed via `run(... llm=…)`)
- [x] Per-clue F1, flag prec/recall, ECE before/after, Brier, selective
      curves, Stage D case-flag precision — `eval/metrics.py`
- [x] Stratified bootstrap CIs (default 1000 resamples) — `eval/bootstrap.py`
- [x] Per-image trace dump under `<out_dir>/traces/<V*>/<image>.trace.json`

### 6.12 Qualitative review
- [x] Decision-trace viewer — `docs/trace_viewer.html`
      (drag any `*.trace.json` onto the drop zone)
- [ ] Manual review of first 20 flagged cases (operator action)
- [ ] Failure mode taxonomy (write-up artefact)

### 6.13 Documentation
- [x] Per-component READMEs — `docs/{perception,retrieval,agent}.md`
- [x] Reproducibility: FAISS `manifest.json` pins source CSV +
      checkpoint sha256; CLI prompts are versioned with the code
- [x] LLM provenance — `VerifiedRecord.meta` and the trace file carry
      the LLM model name supplied by the caller (caller's responsibility
      to log)

---

## 7. Repository structure

```
.
├── perception/
│   ├── multitask.py            # MultiTaskNet, PretrainModule,
│   │                           # FinetuneModule, AuxiliaryCalibrationModule
│   ├── inference.py            # predict_record(), perception_to_record()
│   └── checkpoints/
│       └── phase3_best.ckpt
├── retrieval/
│   ├── build_index.py          # Encode C&C corpus, build FAISS index
│   ├── retrieve.py             # Sanity-check retrieval function
│   └── index/
│       ├── faiss.index
│       └── sidecar.parquet
├── agent/
│   ├── schema.py               # Pydantic models
│   ├── prompts/
│   │   ├── stage_a.txt         # Cross-clue consistency prompt
│   │   └── stage_d.txt         # Algorithm coherence prompt
│   ├── verifier.py             # Orchestrator: stages A → D → aggregate
│   ├── aggregator.py           # Deterministic verification aggregator
│   └── trace.py                # Decision trace serialisation
├── baselines/
│   ├── v0_noop.py
│   ├── v1_confidence_threshold.py
│   ├── v2_rule_stage_a.py
│   ├── v3_rule_stage_a_and_d.py
│   ├── v4_llm_stage_a_only.py
│   └── v5_llm_stage_d_only.py
├── eval/
│   ├── metrics.py              # F1, flag prec/recall, ECE, Brier,
│   │                           # selective curves
│   ├── bootstrap.py            # Stratified bootstrap CIs
│   ├── run.py                  # Evaluation driver for all variants
│   └── trace_viewer.ipynb
├── data/
│   ├── binary_label_map.md
│   ├── splits/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   └── cc_corpus/              # Separate retrieval corpus
└── README.md
```

---

## 8. Workflow

### Step 1 — Preparation (one-time)
1. Verify perception checkpoint loads cleanly and produces sensible
   outputs on a sample test image.
2. Verify zero overlap between the 465-image dataset and the C&C
   retrieval corpus.
3. Build the FAISS index over the C&C corpus.

### Step 2 — Schema and rule-based baselines first
4. Implement the Pydantic schema.
5. Implement V0 (no-op), V1 (confidence threshold), V2 (rule-based
   Stage A), V3 (rule-based A+D).
   *Important: build these before the LLM versions. They define the bar
   the LLM must clear.*
6. Run V0–V3 on the val split; record their flag precisions and
   adjusted-ECEs at matched flag rates.

### Step 3 — LLM components
7. Draft Stage A prompt; test on 5–10 val cases; iterate.
8. Draft Stage D prompt; test on 5–10 val cases; iterate.
9. Implement V4, V5, V6 (full pipeline).
10. Run V4–V6 on the val split; compare against rule-based baselines.

### Step 4 — Decision gate
11. If V6 does not exceed V3 on the val split with reasonable margin,
    stop and analyse why. Either iterate or pivot the framing.
12. If V6 exceeds V3 on val: freeze all prompts, thresholds, and
    aggregation rules.

### Step 5 — Test (once)
13. Run all variants on the 93-image test split.
14. Compute metrics with bootstrap CIs.
15. Generate decision traces for every test case.

### Step 6 — Qualitative
16. Manual review of the first 20 flagged test cases.
17. Failure mode taxonomy.
18. Write up.

---

## 9. Requirements

- Python 3.10+
- PyTorch 2.x, PyTorch Lightning, timm
- faiss-cpu
- pydantic ≥ 2
- An LLM with reliable JSON-mode tool calling (Claude, GPT-4o-class, or
  equivalent open-weight). The LLM model and version must be logged with
  results.
- torchmetrics

---

## 10. Known limitations

1. **Small test set.** 93 images limits the precision of per-clue
   metrics, especially for rare clues. Confidence intervals will be
   wide; this is honest and must be reported as such.

2. **Verification ground truth is the dataset's clue annotations.**
   These annotations themselves have inter-rater disagreement. An agent
   flag is "correct" if it contradicts a label that may itself be wrong.
   This noise floors the achievable flag precision.

3. **LLM non-determinism.** Even at temperature 0, LLM outputs are not
   fully reproducible across model versions. Pin the model version;
   re-evaluate when it changes.

4. **No spatial verification.** The agent does not inspect
   `clue_area_logits` heatmaps. A clue could fire on the wrong region of
   the image and pass cross-clue consistency. Spatial verification would
   require a VLM, which this framework deliberately excludes.

5. **No quality check.** The framework assumes the perception model's
   inputs were usable images. Quality verification is a separate
   problem.

6. **Verification cannot fix systematic perception bias.** If the
   perception head has a known bias on a clue (e.g., over-fires on
   darker skin), the agent has no signal to detect this unless it
   produces internally inconsistent results.

---

## 11. Disclaimer

This software is a research artefact for studying auditability of
dermoscopic feature predictions. It is **not** a medical device, has not
been approved by any regulatory authority, and must not be used as a
substitute for clinical diagnosis or histopathology. The treating clinician
is the diagnostic authority in all cases.

---

## 12. Citation

> Rosendahl C, Cameron A, McColl I, Wilkinson D. Dermatoscopy in routine
> practice — 'chaos and clues'. *Aust Fam Physician* 2012; 41: 482–7.