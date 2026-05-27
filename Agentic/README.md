# Disagreement-Gated LLM Adjudication for Dermoscopic Chaos & Clues

### *Two Learned Opinions, One Semantic Arbiter*

> A framework that pairs a multi-task perception model with a set of
> single-concept binary specialists trained on a different corpus. Per
> concept, the two opinions are compared. When they agree, a deterministic
> ensemble produces the output. When they disagree beyond a tuned
> threshold, an LLM adjudicator reads the full perception record and
> selects which opinion to trust, with a structured rationale.

---

## 1. What this is

A three-component system for auditable C&C feature prediction:

1. A **multi-task perception model** (existing Phase 2 backbone) that emits
   nine clue scores, two chaos scores, per-concept confidences (sigmoid
   margin), and a binary diagnosis from a single shared network. Trained
   on the target dataset.

2. **Eleven single-concept binary specialists** (one per clue, one per
   chaos dimension), each trained on a separate annotated C&C corpus. Each
   specialist sees only one concept's labels and has full capacity for
   that concept.

3. A **disagreement-gated LLM adjudicator** that runs only when the
   multi-task model and the matching specialist disagree by more than a
   tuned threshold. It reads the full perception record and outputs which
   opinion to trust for that concept, with a structured rationale.

When the two opinions agree, no LLM call is made; a deterministic ensemble
produces the output. The LLM is invoked on the minority of cases where
two independently trained learners genuinely conflict.

---

## 2. Why this might add information

Information has to enter the system from somewhere. Three sources:

1. **Specialists have full capacity for one concept.** The multi-task model
   shares its trunk across 11 concepts; for rare clues, effective capacity
   per concept is small. A dedicated specialist can use its full capacity
   on one concept.

2. **Specialists are trained on different data.** The multi-task model is
   trained on the 465-image dataset; specialists are trained on a separate
   annotated C&C corpus. Their errors are decorrelated by both
   architecture and training distribution. This is the strongest source of
   ensembling gain in the framework.

3. **The LLM has cross-concept semantic priors.** When the two predictors
   disagree on clue X, the LLM can examine the other 10 concept predictions
   and the diagnostic prediction, and reason about which pattern is more
   self-consistent. This is reasoning about *structured outputs*, not
   pixels.

Diagnosis is not a downstream target of this framework. The diagnostic head
in the multi-task model produces a diagnostic score for completeness, but
this framework's contribution is to the C&C prediction quality, not to
diagnosis.

---

## 3. Architecture

```
                ┌──────────────────┐
                │      Image       │
                └────────┬─────────┘
                         │
        ┌────────────────┴──────────────────┐
        ▼                                   ▼
┌───────────────────┐         ┌────────────────────────┐
│ Multi-task model  │         │  11 binary specialists │
│ (Phase 2 ckpt,    │         │  (trained on separate  │
│ trained on 465)   │         │   C&C corpus)          │
│                   │         │                        │
│ → p_multi[11]     │         │ → p_spec[11]           │
│ → conf_multi[11]  │         │ → conf_spec[11]        │
│ → diagnosis       │         │                        │
│ → pooled embedding│         │                        │
└────────┬──────────┘         └───────────┬────────────┘
         │                                │
         └────────────┬───────────────────┘
                      ▼
         ┌─────────────────────────┐
         │  Per-concept            │
         │  disagreement gate      │
         │  d_i = |p_multi_i       │
         │       - p_spec_i|       │
         └────┬──────────────┬─────┘
              │              │
   agree (≤τ) │              │ disagree (>τ)
              ▼              ▼
   ┌──────────────┐    ┌──────────────────────┐
   │ Deterministic│    │  LLM adjudicator     │
   │ ensemble     │    │  reads full record,  │
   │ (calibrated  │    │  outputs choice ∈    │
   │ weighted     │    │  {multi, spec,       │
   │ average)     │    │  abstain} + rationale│
   └──────┬───────┘    └──────────┬───────────┘
          └────────────┬──────────┘
                       ▼
         ┌─────────────────────────┐
         │ Final per-concept       │
         │ prediction + provenance │
         │ + structured trace      │
         └─────────────────────────┘
```

### 3.1 Multi-task model (existing)

The Phase 2 `FinetuneModule` checkpoint. Returns per image:
`p_multi[11]` (clue and chaos probabilities), `conf_multi[11]`
(per-concept confidence as the sigmoid margin `max(p, 1-p)`),
`diagnosis_logits`, and `pooled` embedding. Unchanged from prior
framework.

### 3.2 Binary specialists

Eleven binary classifiers, one per concept. Each is built as:

- **Backbone**: same architecture as the multi-task model, initialised
  from ImageNet pretrained weights (or frozen Phase 2 encoder — see
  §6.4 for the design decision).
- **Head**: a single binary classification head specific to that concept.
- **Training data**: the separate annotated C&C corpus, using only the
  label for that specialist's concept.
- **Loss**: binary cross-entropy with focal modulation (γ = 2 default)
  to handle imbalance for rare clues.
- **Calibration**: per-specialist temperature scaling on a held-out
  portion of the C&C corpus.

Specialist outputs are `(p_spec_i, conf_spec_i)` per concept. Confidence
is computed as `max(p, 1-p)` after temperature scaling, since specialists
do not have a dedicated confidence estimator.

### 3.3 Disagreement gate

For each concept *i*, compute `d_i = |p_multi_i - p_spec_i|`.

- If `d_i ≤ τ_i`: deterministic ensemble.
- If `d_i > τ_i`: LLM adjudication for this concept.

Per-concept thresholds `τ_i` are tuned on the val split to a target
adjudication rate (e.g., 20% of val cases trigger at least one
adjudication). This bounds LLM inference cost and avoids adjudicating
trivial differences.

### 3.4 Deterministic ensemble (agree path)

For concepts in the agree set, the final prediction is:

```
p_final_i = w_i * p_multi_i + (1 - w_i) * p_spec_i
```

Per-concept ensemble weights `w_i ∈ [0, 1]` are tuned on the val split
to minimise Brier score on that concept. This allows the framework to
trust the specialist more where it earns it (e.g., rare clues) and the
multi-task model more elsewhere.

Confidence for ensembled output:

```
conf_final_i = max(p_final_i, 1 - p_final_i) *
               (1 - 0.5 * d_i)
```

The disagreement penalty `(1 - 0.5 * d_i)` reduces confidence when the
two opinions diverged, even in the agree regime.

### 3.5 LLM adjudicator (disagree path)

Invoked once per disagreeing concept, with a strict JSON schema. Inputs:

- All 11 multi-task predictions (probabilities and confidences)
- All 11 specialist predictions (probabilities and confidences)
- The diagnostic prediction from the multi-task model
- The specific concept under adjudication and its disagreement magnitude

The LLM's only outputs are:

```
{
  "choice": "multi" | "spec" | "abstain",
  "rationale": string  (≤200 chars, structured citation of which
                       other concept predictions support the choice)
}
```

Choice semantics:
- `multi`: trust the multi-task model's prediction for this concept
- `spec`: trust the specialist's prediction for this concept
- `abstain`: predictions are irreconcilable; downstream output is flagged
  as low-confidence

The LLM **cannot** emit a new probability, cannot modify any other
concept's prediction, cannot recommend a diagnosis, and cannot reference
patient metadata (none is provided). Schema violations terminate with a
fallback: choose the higher-confidence prediction.

### 3.6 What the LLM never does

- Does not see the image
- Does not perform arithmetic on probabilities
- Does not modify the diagnostic prediction
- Does not use patient metadata
- Does not run on agree-cases (cost and reliability bounded by gating)
- Does not make case-level abstention decisions (deterministic rule does)
- Does not modify predictions for other concepts in the same image

---

## 4. The information story (what improves what)

This framework can plausibly improve four things, and the falsification
criteria differ for each:

| Improvement | Source | Falsification baseline |
|---|---|---|
| Per-concept F1 on agree-cases | Specialist + multi-task ensembling | Multi-task alone (V1 below) |
| Per-concept F1 on disagree-cases | LLM adjudication | Trust-higher-confidence (V4 below) |
| Calibration (ECE, Brier) | Ensembling + disagreement-penalty | Multi-task alone |
| Selective F1 under abstention | LLM `abstain` decisions | Confidence-threshold abstention |

**The LLM's headline claim is restricted to disagree-cases.** It is *only*
evaluated on the cases it actually sees. On the full dataset, the LLM's
contribution is diluted by the agree-cases it does not touch. State this
clearly to reviewers: the LLM is a targeted intervention.

---

## 5. Evaluation plan

### 5.1 Dataset
- **465-image dataset**: train/val/test = roughly 60/20/20 = 280/93/93.
  Used to train the multi-task model and to tune/evaluate the
  adjudication framework.
- **Separate annotated C&C corpus**: used *only* to train the 11
  specialists. Must have verified zero overlap with the 465-image
  dataset.

### 5.2 Headline metrics (on 93-image test split)

- **Macro per-concept F1**: full pipeline vs. multi-task alone.
- **Disagree-case macro F1**: full pipeline (LLM adjudicated) vs.
  trust-higher-confidence on the disagree subset.
- **ECE and Brier**: full pipeline vs. multi-task alone.
- **Selective F1 vs. coverage** curve.

### 5.3 Baselines

| ID | Baseline | What it tests |
|---|---|---|
| V0 | Multi-task alone | Status quo |
| V1 | Multi-task + specialist, uniform average | Naive ensemble |
| V2 | Multi-task + specialist, val-tuned weighted average | Ensembling with per-concept weights |
| V3 | V2 + trust-higher-confidence on disagree | Disagreement gating with simple rule |
| V4 | V2 + hand-coded disagreement rules | Cross-concept compatibility table, no LLM |
| V5 | V2 + LLM adjudication on disagree (proposed) | The full system |

**Falsification criteria** (must all hold for the LLM to be justified):

1. V5 > V0 on macro F1, bootstrap CIs excluding zero.
2. V5 > V3 on disagree-case macro F1, bootstrap CIs excluding zero.
3. V5 > V4 on disagree-case macro F1, bootstrap CIs excluding zero.
4. V5's `abstain` decisions have higher per-concept error rate than its
   non-abstained decisions (i.e., abstention is informative).

If V3 ≈ V5: the LLM is not earning its place over a one-line rule.
Report and drop the LLM.

If V4 ≈ V5: cross-concept compatibility can be hand-coded; the LLM is
not contributing semantic reasoning beyond what a table encodes. Report
and drop the LLM.

If V1 ≈ V0 or V2 ≈ V0: the specialist ensemble itself is not helping;
the whole framework's premise is undermined. Stop and analyse.

### 5.4 Secondary analyses

- **Adjudication rate**: what fraction of (case, concept) pairs trigger
  the LLM? Sensitivity to τ.
- **LLM agreement with itself**: re-run LLM adjudication 5 times per
  case with temperature 0; report inter-run agreement.
- **LLM choice distribution**: how often does it pick multi, spec,
  abstain? Per-concept breakdown.
- **Cost analysis**: average LLM calls per image, total tokens.

### 5.5 Statistical reporting

- Stratified bootstrapping (≥1000 resamples), within concept for
  per-concept metrics.
- 95% CIs on every reported number.
- Per-concept results reported individually, not just macro.
- Disagree-case results reported alongside their support count
  (some concepts will have very few disagreement cases).

---

## 6. Implementation checklist

### 6.1 Perception layer (existing)
- [x] Phase 1 / 2 / 3 multi-task model trained
- [x] `MultiTaskNet.forward()` returns `pooled` in its output dict
      (existing patch in `CGCL/models/cgcl/multitask_module.py`)
- [x] `predict_record()` returns the 11-concept probability,
      confidence, and diagnosis as JSON-serialisable dict
      (`Agentic/perception/inference.py`; record exposes
      `p_multi_vector()` / `conf_multi_vector()` / `concept_names()`)

### 6.2 Specialist training (the load-bearing new work)
- [x] Overlap audit — `specialists/overlap_audit.py` (filename +
      optional sha256 content check)
- [x] `BinarySpecialistModule` — `specialists/binary_specialist.py`
      with focal BCE + per-specialist `pos_weight`, optional encoder
      freezing, LBFGS temperature scaling on the held-out C&C split
- [x] Training CLI — `specialists/train_specialist.py` (one specialist
      per invocation, loop over 11 concepts via shell)
- [x] Per-specialist temperature calibration on a deterministic
      hash-based C&C val portion (val_frac default 0.15)
- [x] Per-specialist Lightning `val_auroc` / `val_f1` logged each
      epoch — surface failing specialists before integration
- [x] Per-specialist threshold tuning is handled by the **deterministic
      ensemble** (`ensemble.deterministic.tune_thresholds`) on the
      Annotated_data val split rather than on C&C, because the threshold
      is what the final ensemble operates against, not the standalone
      specialist

### 6.3 Decide specialist backbone strategy
- [x] **Operator's choice (over the README defaults):** start from
      the **Phase 1 multi-task checkpoint** (encoder pretrained on the
      chaos_and_clues corpus), train the binary head per concept on
      chaos_and_clues, then optionally fine-tune on the smaller
      Annotated_data train split for the same concept.
      Implemented in `specialists/train_specialist.py`:

      * encoder is loaded from `--init_ckpt` (Phase 1) and frozen by
        default;
      * the binary head is trained on `--cc_train_csv` (focal BCE,
        per-specialist `pos_weight` from observed imbalance);
      * `--finetune_csv` triggers an optional fine-tune stage on
        Annotated_data with the same concept's labels;
      * `--unfreeze_all` lets the encoder move during fine-tune;
      * temperature is calibrated post-hoc on the C&C val split.

      This is essentially Option A (frozen Phase 1 encoder + head) with
      an Option B-style fine-tune escape hatch. The decorrelation
      argument lands on different head, different loss, different
      effective training data after fine-tune.

### 6.4 Build the specialist inference layer
- [x] `SpecialistEnsemble.predict_record(image)` and
      `predict_batch(images)` returning per-concept
      `SpecialistPrediction(prob, confidence, kind)` —
      `specialists/ensemble.py`
- [x] Batched inference over the 465-image splits — used by
      `eval/run.py::encode_specialists`
- [x] Disk cache as `specialist_predictions.parquet` (one row per image
      with 11 prob/conf columns); re-run with `--force_encode`

### 6.5 Build the disagreement gate
- [x] Per-concept `τ_i` — `ensemble/gate.DisagreementGate`
- [x] `DisagreementGate.tune_for_target_rate(...)` chooses τ at any
      target overall rate (per-concept or global)
- [x] Sensitivity analysis hook — `--target_adjudication_rate` on
      `eval/run.py` (rerun at 0.10, 0.20, 0.30)

### 6.6 Build the deterministic ensemble (agree path)
- [x] `ensemble_agree(p_multi, p_spec, weights, disagreement_magnitudes)`
      — `ensemble/deterministic.py`
- [x] Per-concept `w_i` tuned on val by `tune_weights_brier` (grid
      search minimising Brier per concept; falls back to 1.0 when a
      specialist is missing)
- [x] Confidence with `(1 - 0.5 * d_i)` disagreement penalty

### 6.7 Build the LLM adjudicator (disagree path)
- [x] Pydantic schemas — `adjudicator/schema.py` (`AdjudicationInput`,
      `AdjudicationOutput`, `AdjudicationDecision`, `ConceptOpinion`)
- [x] System prompt — `adjudicator/prompts/adjudicate.txt`:
      11-concept textbook abstracts; Rosendahl coherence priors;
      pairwise compatibility table; demographic terms / numeric
      probabilities / cross-concept edits / diagnosis edits forbidden
- [x] One LLM call per disagreeing concept — `Adjudicator.adjudicate`
      and `adjudicate_many`
- [x] Strict JSON validation + one bounded retry on parse failure;
      schema-violation → deterministic fallback (trust higher
      confidence) — `StrictJSONLLMClient`
- [x] Trace logging — `adjudicator/trace.py` writes one JSON per
      `(image, concept)` adjudication when `trace_dir` is set;
      records input, raw LLM output, parsed output, applied
      decision, prompt sha256, LLM model name

### 6.8 Build the deterministic baselines (V3 and V4)
- [x] V0 multi-task alone — `ensemble.baselines.run_v0`
- [x] V1 uniform-average ensemble — `run_v1`
- [x] V2 val-tuned weighted average — `run_v2`
- [x] V3 V2 + trust-higher-confidence on disagree-cells — `run_v3`
- [x] V4 V2 + hand-coded disagreement rule table — `run_v4`

### 6.9 Develop on val, freeze, then test
- [x] All τ, w tuned on val — `eval.run.run()` runs
      `tune_weights_brier` and `DisagreementGate.tune_for_target_rate`
      on the val split before evaluating on test
- [ ] LLM prompt iterated on val examples — manual operator step
      (prompt file under `adjudicator/prompts/`)
- [ ] Test run happens exactly once — operator discipline

### 6.10 Run the test evaluation
- [x] All variants V0-V5 — `eval/run.py` (V5 active when an LLM
      callable is supplied via `run(..., llm=…)`)
- [x] Headline metrics + stratified bootstrap CIs (1000 resamples)
      — `eval/metrics.py` + `eval/bootstrap.py`
- [x] Per-concept breakdowns — `per_concept_f1`
- [x] Adjudication rate (overall + per-concept) — `adjudication_rate`
- [x] Per-image per-concept decision traces under
      `<out_dir>/test/traces/`
- [ ] LLM self-consistency (multi-run) — operator runs the pipeline
      `K` times with the same `llm` callable and diffs the traces

### 6.11 Qualitative review (operator actions)
- [ ] Manual review of abstain cases
- [ ] Manual review of multi-vs-spec choices
- [ ] Failure mode taxonomy

### 6.12 Documentation and reproducibility
- [x] LLM model name pinned in `report.json` via
      `V5Config.llm_model_name`
- [x] Prompt sha256 captured in every `AdjudicationDecision`
- [x] Seed-controlled bootstrap; cached specialist predictions
      (parquet); per-checkpoint inspector output in the report

---

## 7. Repository structure

```
.
├── perception/
│   ├── multitask.py            # Existing Phase 2 multi-task model
│   ├── inference.py            # predict_record()
│   └── checkpoints/
│       └── phase2_best.ckpt
├── specialists/
│   ├── binary_specialist.py    # BinarySpecialistModule
│   ├── train_specialist.py     # CLI for training one specialist
│   ├── ensemble.py             # SpecialistEnsemble.predict()
│   └── checkpoints/
│       ├── clue_0.ckpt
│       ├── ...
│       └── chaos_1.ckpt
├── adjudicator/
│   ├── schema.py               # Pydantic models for LLM I/O
│   ├── prompts/
│   │   └── adjudicate.txt      # System prompt
│   ├── llm_client.py           # Strict-JSON LLM wrapper
│   ├── adjudicator.py          # adjudicate(concept, record) → choice
│   └── trace.py
├── ensemble/
│   ├── gate.py                 # Disagreement gate, per-concept τ
│   ├── deterministic.py        # Agree-path ensemble
│   ├── baselines.py            # V0–V4
│   └── pipeline.py             # End-to-end V5 pipeline
├── eval/
│   ├── metrics.py              # F1, ECE, Brier, selective curves
│   ├── bootstrap.py
│   ├── run.py                  # Evaluation driver
│   └── trace_viewer.ipynb
├── data/
│   ├── splits/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   ├── cc_corpus/              # Separate specialist training data
│   └── overlap_audit.md        # Documents zero-overlap verification
└── README.md
```

---

## 8. Workflow

### Step 1 — Specialist training (the main new work)
1. Audit C&C corpus for overlap with the 465-image dataset.
2. Decide specialist backbone strategy (§6.4).
3. Train 11 specialists on the C&C corpus.
4. Per-specialist calibration on held-out C&C portion.
5. Sanity check: each specialist's macro F1 on C&C held-out is above
   floor.

### Step 2 — Specialist inference on 465-image data
6. Run all specialists on the 465-image train/val/test splits.
7. Cache predictions to disk.
8. Run the existing multi-task model on the same splits; cache
   predictions.

### Step 3 — Build deterministic components first
9. Implement V0 (multi-task alone), V1 (uniform avg), V2 (weighted avg).
10. Tune ensemble weights on val.
11. Implement V3 (trust-higher-confidence) and V4 (hand-coded rules).
12. Run V0–V4 on val. Record their disagree-case F1.

### Step 4 — LLM adjudicator
13. Draft prompt; test on ~10 val disagreement cases; iterate.
14. Implement schema validation and fallback.
15. Run V5 on val.

### Step 5 — Decision gate
16. If V5 ≤ V3 or V5 ≤ V4 on val disagree-case F1: stop. The LLM is
    not earning its place. Publish V2 or V4 as the contribution.
17. If V5 beats V3 and V4 on val: freeze everything.

### Step 6 — Test (once)
18. Run V0–V5 on the 93-image test split.
19. Compute all metrics with bootstrap CIs.
20. Generate decision traces.

### Step 7 — Qualitative analysis and write-up
21. Manual review of LLM choices.
22. Failure mode taxonomy.
23. Cost report.
24. Write up — including the negative result if the falsification
    criteria are not met.

---

## 9. Requirements

- Python 3.10+
- PyTorch 2.x, PyTorch Lightning, timm
- pydantic ≥ 2
- An LLM with reliable JSON-mode tool calling. Pin the model version.
- torchmetrics

---

## 10. Known limitations

1. **The LLM's headline domain is small.** It is only evaluated on
   disagree-cases. If the disagreement rate is low, the LLM affects few
   predictions, and statistical power for the LLM-specific claim is
   limited even with bootstrap CIs.

2. **LLM contribution is bounded above by disagree-case fraction.** If
   only 15% of (case, concept) pairs disagree, the LLM cannot improve
   overall macro F1 by more than ~15% of the agreement-case F1 gap.
   Honest framing: this is a targeted intervention, not a global lift.

3. **Specialist quality is the binding constraint.** If specialists are
   weak (especially on rare clues), disagreements will be uninformative
   and the LLM has nothing to arbitrate. Specialist sanity checks
   (§6.2) are non-negotiable.

4. **LLM non-determinism.** Even at temperature 0, outputs are not
   fully reproducible across LLM versions. Pin the model; re-evaluate
   when it changes.

5. **No spatial check.** The LLM never sees the image, only structured
   outputs. A clue firing on the wrong region of the image will pass
   adjudication if its probability and context look consistent.

6. **Verification ground truth is the dataset's labels.** Those labels
   themselves have inter-rater disagreement. The achievable flag
   precision is floored by label noise. If you have inter-rater data,
   surface it as the ceiling.

7. **Diagnosis is not improved.** This framework targets C&C prediction
   quality. Diagnosis remains the multi-task model's output. Reviewers
   may ask why C&C quality matters if diagnosis doesn't improve. The
   answer is auditability: the system's structured outputs become more
   trustworthy for clinician inspection, even if the diagnostic
   bottom-line is unchanged.

---

## 11. Disclaimer

This software is a research artefact. It is **not** a medical device,
has not been approved by any regulatory authority, and must not be used
as a substitute for clinical diagnosis or histopathology. The treating
clinician is the diagnostic authority in all cases.

---

## 12. Citation

> Rosendahl C, Cameron A, McColl I, Wilkinson D. Dermatoscopy in routine
> practice — 'chaos and clues'. *Aust Fam Physician* 2012; 41: 482–7.