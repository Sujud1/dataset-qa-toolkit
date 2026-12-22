"""Dataset statistics: class distribution, box geometry, objects per image, gaps.

:func:`compute_metrics` returns a plain dict (JSON-serialisable apart from the
pandas objects under ``frames``) consumed by the report and the CLI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .schema import Dataset

#: COCO size buckets, by box area in pixels.
SMALL_MAX = 32**2
MEDIUM_MAX = 96**2


@dataclass
class Metrics:
    n_images: int
    n_annotations: int
    n_classes: int
    n_unannotated: int
    class_counts: pd.DataFrame  # class_name, count, share, images
    per_image: pd.Series  # objects per image, indexed by file_name (0 for empty images)
    boxes: pd.DataFrame  # valid boxes + area, rel_area, aspect, cx_rel, cy_rel, size_bucket
    size_buckets: dict[str, int]
    imbalance_ratio: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Compact, JSON-friendly summary."""
        return {
            "n_images": self.n_images,
            "n_annotations": self.n_annotations,
            "n_classes": self.n_classes,
            "n_unannotated": self.n_unannotated,
            "class_counts": self.class_counts.to_dict(orient="records"),
            "objects_per_image": {
                "mean": float(self.per_image.mean()) if len(self.per_image) else 0.0,
                "median": float(self.per_image.median()) if len(self.per_image) else 0.0,
                "max": int(self.per_image.max()) if len(self.per_image) else 0,
            },
            "size_buckets": self.size_buckets,
            "imbalance_ratio": self.imbalance_ratio,
            "warnings": self.warnings,
        }


def size_bucket(area: float) -> str:
    if area < SMALL_MAX:
        return "small"
    if area < MEDIUM_MAX:
        return "medium"
    return "large"


def box_table(ds: Dataset) -> pd.DataFrame:
    """Valid boxes (positive size, known image size) with derived geometry columns."""
    a = ds.annotations.dropna(subset=["x_min", "y_min", "w", "h"])
    a = a[(a.w > 0) & (a.h > 0)].copy()
    a["area"] = a.w * a.h
    a["aspect"] = a.w / a.h
    img_area = a.width * a.height
    a["rel_area"] = np.where(img_area > 0, a.area / img_area, np.nan)
    a["cx_rel"] = (a.x_min + a.w / 2) / a.width
    a["cy_rel"] = (a.y_min + a.h / 2) / a.height
    a["size_bucket"] = a.area.map(size_bucket)
    a["class_name"] = a.class_name.where(a.class_name.notna(), "class_" + a.class_id.astype(int).astype(str))
    return a.reset_index(drop=True)


def compute_metrics(
    ds: Dataset,
    *,
    imbalance_threshold: float = 10.0,
    min_samples: int = 10,
) -> Metrics:
    """Compute statistics and human-readable gap warnings.

    Warnings fire when the largest/smallest class ratio exceeds
    ``imbalance_threshold``, when a class has fewer than ``min_samples`` boxes
    (or none at all), and when a COCO size bucket is empty or under 5 %.
    """
    images = ds.images
    boxes = box_table(ds)
    ann = ds.annotations

    names = dict(ds.classes)
    for cid in ann.class_id.dropna().unique():
        names.setdefault(int(cid), f"class_{int(cid)}")
    counts = ann.groupby("class_id").size()
    img_counts = ann.groupby("class_id").file_name.nunique()
    cc = pd.DataFrame(
        {
            "class_id": list(names),
            "class_name": [names[c] for c in names],
            "count": [int(counts.get(c, 0)) for c in names],
            "images": [int(img_counts.get(c, 0)) for c in names],
        }
    )
    total = int(cc["count"].sum())
    cc["share"] = cc["count"] / total if total else 0.0
    cc = cc.sort_values("count", ascending=False).reset_index(drop=True)

    per_image = ann.groupby("file_name").size().reindex(images.file_name, fill_value=0)
    per_image.index.name = "file_name"

    buckets = {b: int((boxes.size_bucket == b).sum()) for b in ("small", "medium", "large")}

    # Imbalance is measured over the declared classes; boxes with unknown ids
    # are already reported as errors by the checks.
    known = cc[cc.class_id.isin(ds.classes)] if ds.classes else cc
    present = known[known["count"] > 0]
    nonzero = present["count"]
    ratio = float(nonzero.max() / nonzero.min()) if len(nonzero) else 0.0

    warnings: list[str] = []
    if len(nonzero) >= 2 and ratio > imbalance_threshold:
        top, low = present.iloc[0], present.iloc[-1]
        warnings.append(
            f"Class imbalance: '{top.class_name}' has {ratio:.1f}x more boxes than '{low.class_name}' "
            f"({top['count']} vs {low['count']}; threshold {imbalance_threshold:g}x)."
        )
    for r in cc.itertuples():
        if r.count == 0:
            warnings.append(f"Class '{r.class_name}' has no annotations at all.")
        elif r.count < min_samples:
            warnings.append(f"Class '{r.class_name}' has only {r.count} box{'es' if r.count != 1 else ''} (< {min_samples}).")
    n_boxes = sum(buckets.values())
    if n_boxes:
        for b, n in buckets.items():
            if n == 0:
                warnings.append(f"No {b} objects (COCO size bucket) - the model will not learn them.")
            elif n / n_boxes < 0.05:
                warnings.append(f"Only {n} {b} objects ({n / n_boxes:.0%} of boxes).")
    n_unann = int((per_image == 0).sum())
    if len(images) and n_unann / len(images) > 0.2:
        warnings.append(f"{n_unann} of {len(images)} images ({n_unann / len(images):.0%}) have no annotations.")

    return Metrics(
        n_images=len(images),
        n_annotations=len(ann),
        n_classes=len(names),
        n_unannotated=n_unann,
        class_counts=cc[["class_id", "class_name", "count", "share", "images"]],
        per_image=per_image,
        boxes=boxes,
        size_buckets=buckets,
        imbalance_ratio=ratio,
        warnings=warnings,
    )
