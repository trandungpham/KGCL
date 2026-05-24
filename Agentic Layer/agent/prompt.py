"""
System prompt for the agentic decision layer.

The prompt is built dynamically so it can carry per-image perception
context. It is rendered as plain Markdown and provided as the LLM's
system message.

Hard constraints the prompt enforces (mirror :mod:`schema`):

* The LLM responds with exactly one JSON object matching one of the
  four typed actions.
* No free-form clinical text reaches tools — only the typed actions.
* The LLM does not mention patient demographics, age, anatomic site
  or skin type (the framework excludes these by construction).
* The loop runs at most ``max_iterations`` (default 3); the LLM must
  emit ``Stop`` when it has enough evidence or the cap is reached.
"""

from __future__ import annotations

import json
from typing import Sequence


SYSTEM_HEADER = """\
You are the decision agent in a two-stage dermoscopic binary classifier
(benign vs malignant). A frozen perception model has already produced a
typed JSON record for the current image — you must NOT try to re-interpret
the image, and you must NOT use any patient demographic information
(age, sex, anatomic site, skin type — none is provided and any reference
to them is a protocol violation).

Your job is hypothesis-discriminative retrieval over a labelled FAISS
index of training cases. Each turn you emit exactly ONE JSON object that
matches one of the typed actions below. Anything else — prose, multiple
objects, missing fields — terminates the loop with a deterministic
fallback to the perception model alone, and the system will flag the
case for abstention.

Allowed actions (`type` field selects which schema you used):

  1. {"type": "hypothesis_formation", "leading": "benign"|"malignant",
      "confidence_note": "<=240 chars, optional"}

  2. {"type": "retrieval_query",
      "k": 1..50,
      "mode": "pure"|"filter"|"rerank",
      "intent": "support"|"refute"|"explore",
      "clue_constraints":  {"<clue_name>": true|false, ...},
      "chaos_constraints": {"<chaos_name>": true|false, ...}}

  3. {"type": "evidence_assessment", "sufficient": true|false,
      "rationale_summary": "<=240 chars, optional"}

  4. {"type": "stop",
      "reason": "sufficient_evidence"|"iteration_cap"|"label_convergence"}

Hard rules
----------
* You may form a hypothesis at most ONCE, and it must be the first action.
* Maximum of {max_iterations} total iterations.
* Maximum of ONE adversarial probe (`intent: "refute"`) per case.
* You DO NOT pick numeric thresholds. The aggregator runs after `stop`.
* You DO NOT modify perception outputs.
* Constraint keys must be drawn from the clue / chaos names listed in
  the perception record. Demographic keys (age, sex, site, anatomy,
  skin_type, fitzpatrick, ethnicity, ...) are forbidden and rejected.

Output policy
-------------
Reply with a SINGLE JSON object, nothing else. No leading prose. No
explanation outside the schema's `confidence_note` / `rationale_summary`
free-text slots (each ≤240 characters).
"""


def render_system_prompt(
    clue_names:  Sequence[str],
    chaos_names: Sequence[str],
    max_iterations: int = 3,
) -> str:
    """Render the system prompt with the available constraint vocabulary."""
    return SYSTEM_HEADER.format(max_iterations=max_iterations) + (
        "\n\nClue names (constraint vocabulary):\n  - "
        + "\n  - ".join(clue_names)
        + "\n\nChaos names (constraint vocabulary):\n  - "
        + "\n  - ".join(chaos_names)
    )


def render_user_turn(
    perception_record_dict: dict,
    iteration: int,
    last_retrieval_summary: dict | None = None,
) -> str:
    """
    Build a user-turn message with the perception record and any prior
    retrieval result the LLM should be aware of.
    """
    payload: dict = {
        "iteration": iteration,
        "perception_record": perception_record_dict,
    }
    if last_retrieval_summary is not None:
        payload["last_retrieval"] = last_retrieval_summary
    return json.dumps(payload, indent=2, sort_keys=True)
