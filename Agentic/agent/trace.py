"""
Structured trace serialisation.

One JSON file per image is written when the verifier is configured with
``trace_dir``. Each trace contains:

* the input perception record (verbatim),
* the raw Stage A and Stage D LLM strings,
* the parsed / validated outputs,
* the deterministic aggregator's verified record.

The HTML trace viewer (`Agentic/docs/trace_viewer.html`) consumes this
file directly.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class VerificationTrace:
    image_id: str
    started_at: float = field(default_factory=lambda: time.time())
    events: List[Dict[str, Any]] = field(default_factory=list)

    def add(self, kind: str, payload: Dict[str, Any]) -> None:
        self.events.append({
            "kind": kind,
            "timestamp": time.time(),
            "payload": payload,
        })

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id":   self.image_id,
            "started_at": self.started_at,
            "ended_at":   self.events[-1]["timestamp"] if self.events else self.started_at,
            "events":     self.events,
        }

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(self.to_dict(), f, indent=2, default=_to_json_safe)
        return path


def _to_json_safe(obj: Any) -> Any:
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"object of type {type(obj).__name__} is not JSON-serialisable")
