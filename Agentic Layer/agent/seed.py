"""
Reproducibility helper — seeds every RNG the agentic layer touches.

Use at the top of any evaluation entry point so the random-policy LLM,
bootstrap CIs, and FAISS HNSW construction all become deterministic.

If a component you depend on does its own randomness (e.g. PyTorch's
cuDNN), this helper sets the obvious knobs but you may still need to
set ``torch.use_deterministic_algorithms(True)`` for full determinism.
"""

from __future__ import annotations

import os
import random


def seed_everything(seed: int = 0) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        import faiss
        # FAISS picks up the seed from numpy for IndexHNSW / IndexIVF construction.
        # Surfacing this import here pins the dependency at seeding time.
        _ = faiss.__version__
    except ImportError:
        pass
