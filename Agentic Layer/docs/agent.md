# Agent loop (`agent/`)

A fixed-budget, typed-action loop that selects retrievals and hands the
collected evidence to a deterministic aggregator. The LLM never picks
numerical thresholds, never combines probabilities, and never reads
patient demographics — none of those are even surfaced to it.

## Modules

| Module | Role |
| ------ | ---- |
| `schema.py` | Pydantic models for `HypothesisFormation`, `RetrievalQueryCall`, `EvidenceAssessment`, `Stop`. Plus `AgentDecision` and `AggregateResult`. |
| `prompt.py` | System prompt builder (carries the clue/chaos vocabulary into context). |
| `aggregator.py` | Deterministic score combination. `α P_A + (1−α) retrieval_score`, then a Rosendahl-inspired signed prior. |
| `abstain.py`    | Three-way abstention check (score margin, joint min confidence, retrieval entropy). |
| `loop.py`       | `AgentLoop.run(record) → AgentDecision`. Hard iteration cap, single refute probe, schema-violation fallback. |
| `trace.py`      | Append-only structured trace, JSON or JSONL. |
| `seed.py`       | Reproducibility helper (numpy / torch / hash seeding). |

## Calling convention

`AgentLoop` takes an `LLMCallable = Callable[[system_prompt, user_msg], str]`.
The return value is **raw JSON** matching exactly one of the four typed
actions. The loop validates against the schema; any parse or validation
failure routes the case through the fallback path:

* `label = sign(P_A)`
* `score = P_A`
* `abstain = True`
* `fallback = True`
* Trace gets an `error` entry naming the failure mode.

## Stop conditions

The loop terminates on any of:

1. `Stop` action emitted by the LLM.
2. Retrieved-label entropy ≤ `label_entropy_stop_threshold` (default 0.1) —
   strong agreement, no point in another probe.
3. Iteration counter hits `max_iterations` (default 3).

## What the LLM cannot do

* Modify perception outputs.
* Pick numerical thresholds (`alpha`, `tau_abstain`, `tau_conf`).
* Mention demographics — schema validator rejects keys like
  `age`, `sex`, `site`, `anatomy`, `skin_type`, `fitzpatrick`,
  `ethnicity`.
* Issue more than one `intent="refute"` probe per case.
