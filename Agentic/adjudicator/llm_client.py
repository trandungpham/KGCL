"""
Strict-JSON LLM wrapper.

The Adjudicator only ever asks the LLM for a single
:class:`AdjudicationOutput`. This wrapper enforces:

* JSON-only response (LLM-side enforcement plus client-side validation),
* schema validation (Pydantic),
* one bounded retry on validation failure (to absorb a stray
  ```json fence``` or a missing field).

Schema failure after the retry raises and is caught by the caller, which
falls back to the deterministic higher-confidence rule.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Optional

from pydantic import ValidationError

from .schema import AdjudicationOutput


LLMCallable = Callable[[str, str], str]
"""``(system_prompt, user_message) -> raw_string`` (typically JSON)."""


@dataclass
class StrictJSONLLMClient:
    """Wraps an LLMCallable with JSON validation + one retry."""
    llm:          LLMCallable
    model_name:   Optional[str] = None
    max_retries:  int = 1

    def call(self, system_prompt: str, user_message: str) -> AdjudicationOutput:
        attempts: list = []
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            raw = self.llm(system_prompt, user_message)
            attempts.append(raw)
            try:
                data = _coerce_json(raw)
                return AdjudicationOutput.model_validate(data)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_exc = exc
                # Append a brief corrective hint and retry once.
                user_message = (
                    user_message
                    + "\n\n[retry] Your previous reply was rejected: "
                    + f"{type(exc).__name__}: {str(exc)[:200]}. "
                    + "Reply with ONE JSON object matching the schema EXACTLY."
                )
        raise RuntimeError(
            f"LLM produced no valid AdjudicationOutput after {self.max_retries + 1} attempts: "
            f"last error {type(last_exc).__name__}: {last_exc}"
        )


def _coerce_json(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ValueError("LLM output is not a string")
    s = raw.strip()
    # Tolerate stray markdown fences.
    if s.startswith("```"):
        s = s.strip("`")
        # Drop a leading language tag like 'json\n'.
        if s.lower().startswith("json"):
            s = s[4:].lstrip(":").lstrip("\n").lstrip()
    return json.loads(s)
