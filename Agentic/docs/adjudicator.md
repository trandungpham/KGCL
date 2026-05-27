# LLM adjudicator (`adjudicator/`)

The disagree-path component. One LLM call per disagreeing concept,
NOT per image. The adjudicator never sees the image — only the
typed bundle of multi-task + specialist opinions for all 11 concepts.

## Modules

| Module | Role |
| ------ | ---- |
| `schema.py`         | Pydantic models (`AdjudicationInput`, `AdjudicationOutput`, `AdjudicationDecision`). Validators reject demographic terms and numeric probabilities in the rationale. |
| `prompts/adjudicate.txt` | System prompt — textbook concept descriptions, Rosendahl coherence priors, pairwise compatibility table, strict output schema. |
| `llm_client.py`     | `StrictJSONLLMClient` — JSON validation + one bounded retry on parse / schema failure. |
| `adjudicator.py`    | `Adjudicator.adjudicate(payload)`: applies the LLM choice to produce an `AdjudicationDecision`. Falls back to "trust higher confidence" on any exception. |
| `trace.py`          | One JSON file per `(image, concept)` adjudication call. Consumed by `docs/trace_viewer.html`. |

## Calling convention

```python
LLMCallable = Callable[[system_prompt: str, user_message: str], str]
```

Return value is raw JSON. The wrapper parses + validates. Schema-violation
forces the deterministic safety net (trust higher-confidence) — captured
in the trace as a `fallback` event.

## What the LLM cannot do

* Emit a probability (the rationale validator rejects numeric tokens).
* Modify other concepts on the same image.
* Reference patient metadata (age / sex / anatomic site / skin type /
  Fitzpatrick / ethnicity).
* Recommend a diagnosis.
* See the image.

Forbidden tokens are enforced by `AdjudicationOutput`'s Pydantic
validator; any rationale that includes them raises and triggers the
fallback.

## Cost analysis

The LLM is invoked once per `(image, concept)` cell where the gate
fires. With a target adjudication rate of 20% and N=93 test images
× 11 concepts, expected call count is ~204 per test run. The runner
records the actual count, model name, and per-concept rates in
`report.json`.
