"""Perception adapter: load a Phase 3 checkpoint and emit a JSON record."""

from .record import PerceptionRecord
from .inference import (
    PerceptionModel,
    perception_to_record,
    predict_record,
)

__all__ = [
    "PerceptionRecord",
    "PerceptionModel",
    "perception_to_record",
    "predict_record",
]
