# Verification agent (`agent/`)

A fixed-step pipeline: Stage A → Stage D → deterministic aggregator.
Neither stage runs in a loop; both are validated against Pydantic
schemas before any output reaches the aggregator.

## Modules

| Module | Role |
| ------ | ---- |
| `schema.py`     | Pydantic models (`PerceptionRecordSchema`, `ClueVerificationOutput`, `CoherenceVerificationOutput`, `VerifiedRecord`, etc). Demographic terms are rejected by validator. |
| `prompts/stage_a.txt` | System prompt — textbook descriptions of the 9 clues + the pairwise compatibility prior. |
| `prompts/stage_d.txt` | System prompt — Rosendahl-derived coherence rules. |
| `verifier.py`   | `Verifier` orchestrator + `LLMCallable` type. Either stage can be `None` (stub). Schema-violation fallback to V0 (no flagging). |
| `aggregator.py` | Deterministic verification aggregator. Confidence-adjustment policy (1.0×/0.5×/0.25×) + abstain policy. |
| `trace.py`      | One JSON file per image when `trace_dir` is set. |

## Calling convention

`LLMCallable = Callable[[system_prompt, user_message], str]`. The
return value is **raw JSON** matching exactly one of the typed schemas.
JSON parse errors and Pydantic validation errors both route the case
to the fallback path (V0, abstain unchanged, `fallback=True` on the
verified record, error captured in the trace).

## What the LLM cannot do

* Modify `diagnosis_logits`, `clue_logits`, `chaos_logits` — it only
  attaches per-clue status tags and a coherence judgement.
* Refer to demographics (age, sex, anatomic site, skin type,
  Fitzpatrick, ethnicity, "patient"). The Pydantic validator rejects
  any rationale containing those tokens.
* Run unbounded loops — every variant is one Stage A call + one Stage
  D call.

## Aggregator policy

Per-clue:

| Stage A status | confidence factor |
| -------------- | ----------------- |
| `confirmed`    | × 1.00            |
| `flagged`      | × 0.50            |
| `downgraded`   | × 0.25            |

Case-level abstain (triggers `case_abstain=True`):

* Stage D returned `coherent=False`, OR
* `n_flagged >= flagged_threshold` (default 3), OR
* `joint_min_confidence < joint_conf_floor` (default 0.40).

All thresholds tunable on the val split (`AggregatorConfig`).
