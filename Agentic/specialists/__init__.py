"""
Eleven single-concept binary specialists.

Each specialist starts from a Phase 1 backbone checkpoint (encoder
pretrained on the chaos_and_clues corpus) and trains a single
binary head on one concept's labels. Optionally fine-tunes on the
smaller Annotated_data split.

Decorrelation from the multi-task model comes from three places:

1. Different output head (single-concept binary vs 11-way multi-task).
2. Different loss (focal vs the multi-task model's BCE + alignment).
3. Different effective data — the specialist sees only its one concept's
   labels, on a corpus the multi-task model was not necessarily trained on.
"""

from .binary_specialist import (
    BinarySpecialistModule, BinarySpecialistNet, SpecialistConfig,
)
from .dataset           import SingleConceptDataset, build_loaders
from .ensemble          import SpecialistEnsemble, SpecialistPrediction

__all__ = [
    "BinarySpecialistModule", "BinarySpecialistNet", "SpecialistConfig",
    "SingleConceptDataset", "build_loaders",
    "SpecialistEnsemble", "SpecialistPrediction",
]
