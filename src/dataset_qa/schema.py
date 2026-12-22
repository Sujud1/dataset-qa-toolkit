"""Canonical in-memory representation of a bbox dataset.

Every loader returns a :class:`Dataset`. Its ``df`` has one row per annotation
with the columns in :data:`COLUMNS`; boxes are absolute pixels in
``x_min, y_min, w, h`` (COCO convention). An image without annotations still
appears as a single row whose bbox / class columns are NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "image_id",
    "file_name",
    "width",
    "height",
    "class_id",
    "class_name",
    "x_min",
    "y_min",
    "w",
    "h",
    "source",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class Dataset:
    """A loaded dataset plus everything the loaders noticed on the way."""

    df: pd.DataFrame
    classes: dict[int, str]
    fmt: str
    # Problems found while parsing: list of dicts with keys
    # file_name, check, severity, detail (same shape as the issues table).
    load_issues: list[dict] = field(default_factory=list)
    #: Folder that ``file_name`` is relative to (None if unknown).
    images_dir: Path | None = None

    @property
    def annotations(self) -> pd.DataFrame:
        """Rows that carry a box (drops the placeholder rows of empty images)."""
        return self.df[self.df["class_id"].notna()].copy()

    @property
    def images(self) -> pd.DataFrame:
        """One row per image: image_id, file_name, width, height."""
        return (
            self.df[["image_id", "file_name", "width", "height"]]
            .drop_duplicates("file_name")
            .reset_index(drop=True)
        )


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64" if c in _NUMERIC else "object") for c in COLUMNS})


_NUMERIC = {"image_id", "width", "height", "class_id", "x_min", "y_min", "w", "h"}


def make_frame(rows: list[dict]) -> pd.DataFrame:
    """Build a canonical DataFrame from row dicts (missing keys become NaN)."""
    if not rows:
        return empty_frame()
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[COLUMNS]
    for c in _NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def issue(file_name: str, check: str, severity: str, detail: str) -> dict:
    return {"file_name": file_name, "check": check, "severity": severity, "detail": detail}
