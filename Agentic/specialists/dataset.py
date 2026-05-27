"""
Single-concept binary dataset for specialist training.

Two formats are supported transparently:

* **C&C corpus shape** — CSV with ``image, mask_name, vector_name,
  structure_is_chaotic, colour_is_chaotic, diagnosis`` columns, with
  the clue vector stored as a 9-element ``.npy`` referenced by
  ``vector_name``. (``chaos_and_clues/train.csv``).
* **Annotated_data shape** — same columns plus ``binary_label`` etc.
  (``Annotated_data/{train,val,test}.csv``).

The dataset yields ``{"imgs": [3, H, W], "label": int}`` — exactly one
binary supervision signal per item, drawn from the assigned concept.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


_CHAOS_COL_TO_INDEX: Dict[str, int] = {
    "structure_is_chaotic": 0,
    "colour_is_chaotic":    1,
}


class SingleConceptDataset(Dataset):
    """
    Args:
        csv_path:        path to the CSV
        image_dir:       directory of images
        vector_dir:      directory of clue vectors (``.npy``)
        concept_kind:    ``"clue"`` or ``"chaos"``
        concept_index:   for ``clue``, index 0..K-1; for ``chaos``, 0 or 1.
        train:           if True, light augmentation; else center crop only.
        img_size:        side length after the centre crop / resize.
    """

    def __init__(
        self,
        csv_path:    Path,
        image_dir:   Path,
        vector_dir:  Optional[Path],
        concept_kind: str,
        concept_index: int,
        *,
        train:    bool = True,
        img_size: int  = 224,
        image_col: str = "image",
        image_ext: str = ".jpg",
    ):
        self.df = pd.read_csv(csv_path)
        self.image_dir  = Path(image_dir)
        self.vector_dir = Path(vector_dir) if vector_dir else None
        self.concept_kind  = concept_kind
        self.concept_index = concept_index
        self.train = train
        self.img_size = img_size
        self.image_col = image_col
        self.image_ext = image_ext

        if concept_kind == "chaos":
            # Resolve the column name once for fast lookup.
            chaos_columns = [c for c, i in _CHAOS_COL_TO_INDEX.items() if i == concept_index]
            if not chaos_columns:
                raise ValueError(f"unknown chaos index {concept_index}")
            col = chaos_columns[0]
            if col not in self.df.columns:
                raise ValueError(f"CSV {csv_path} missing chaos column {col!r}")
            self._chaos_col = col
        elif concept_kind != "clue":
            raise ValueError(f"unknown concept_kind {concept_kind!r}")

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        image_id = str(row[self.image_col])
        img = self._load_image(image_id)
        label = self._load_label(row)
        return {"imgs": img, "label": torch.tensor(int(label), dtype=torch.long),
                "image_id": image_id}

    # ------------------------------------------------------------------
    def _load_image(self, image_id: str) -> torch.Tensor:
        path = self.image_dir / f"{image_id}{self.image_ext}"
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"missing image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        img = img[y0:y0 + s, x0:x0 + s]
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        if self.train:
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :].copy()
            if np.random.rand() < 0.5:
                img = img[::-1, :, :].copy()
        arr = img.astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return torch.from_numpy(arr).permute(2, 0, 1)

    def _load_label(self, row: pd.Series) -> int:
        if self.concept_kind == "chaos":
            return int(bool(row[self._chaos_col]))
        if self.vector_dir is None:
            raise ValueError("vector_dir is required for clue specialists")
        path = self.vector_dir / str(row["vector_name"])
        vec = np.load(path).astype(np.uint8)
        if self.concept_index >= len(vec):
            raise ValueError(f"concept_index {self.concept_index} out of range for "
                             f"vector of length {len(vec)} in {path}")
        return int(vec[self.concept_index])

    # ------------------------------------------------------------------
    def pos_neg_counts(self) -> Tuple[int, int]:
        """Quick imbalance probe — used to set pos_weight on the loss."""
        n_pos = 0
        n_neg = 0
        for i in range(len(self.df)):
            n_pos += int(self._load_label(self.df.iloc[i]) == 1)
        n_neg = len(self.df) - n_pos
        return n_pos, n_neg


# ----------------------------------------------------------------------
def build_loaders(
    train_csv:   Path,
    val_csv:     Optional[Path],
    image_dir:   Path,
    vector_dir:  Path,
    concept_kind: str,
    concept_index: int,
    *,
    batch_size:   int = 16,
    num_workers:  int = 2,
    img_size:     int = 224,
):
    train_ds = SingleConceptDataset(
        train_csv, image_dir, vector_dir, concept_kind, concept_index,
        train=True, img_size=img_size,
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        drop_last=False,
    )
    val_loader = None
    if val_csv is not None:
        val_ds = SingleConceptDataset(
            val_csv, image_dir, vector_dir, concept_kind, concept_index,
            train=False, img_size=img_size,
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        )
    return train_loader, val_loader, train_ds
