"""
Structured trace serialisation.

Every decision, query, retrieval result, and the final aggregator output
is appended to a :class:`Trace`. Traces are written as JSON lines (one
event per line) so they can be tailed live during evaluation and replayed
by the trace viewer.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TraceStep:
    iteration: int
    kind: str                  # 'hypothesis' | 'retrieval' | 'assessment' | 'stop' | 'aggregate' | 'abstain' | 'error'
    payload: Dict[str, Any]
    timestamp: float = field(default_factory=lambda: time.time())


@dataclass
class Trace:
    image_id: str
    started_at: float = field(default_factory=lambda: time.time())
    steps: List[TraceStep] = field(default_factory=list)

    # ------------------------------------------------------------------
    def add(self, iteration: int, kind: str, payload: Dict[str, Any]) -> None:
        self.steps.append(TraceStep(iteration=iteration, kind=kind, payload=payload))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "started_at": self.started_at,
            "ended_at":   self.steps[-1].timestamp if self.steps else self.started_at,
            "steps":      [asdict(s) for s in self.steps],
        }

    # ------------------------------------------------------------------
    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            json.dump(self.to_dict(), f, indent=2, default=_to_json_safe)
        return path

    def append_jsonl(self, path: Path) -> None:
        """Append every step from this trace to ``path`` as JSON lines."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            for step in self.steps:
                line = {"image_id": self.image_id, **asdict(step)}
                f.write(json.dumps(line, default=_to_json_safe) + "\n")


def _to_json_safe(obj: Any) -> Any:
    # Pydantic models and dataclasses already serialise via asdict; this
    # fallback covers numpy scalars, sets, and other awkward types.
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
