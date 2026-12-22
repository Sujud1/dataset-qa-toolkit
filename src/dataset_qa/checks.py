"""Validation checks. Each check returns a list of issue dicts.

Issue table columns: ``file_name, check, severity, detail``; severity is
``error`` (the label is wrong and will hurt training) or ``warning`` (worth a
look, may be intentional).

Load-time problems found by :mod:`dataset_qa.loaders` are merged in:
``missing_label``, ``empty_label``, ``orphan_label``, ``malformed_line``,
``unknown_class``, ``missing_image``, ``unreadable_image``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import Dataset, issue

ISSUE_COLUMNS = ["file_name", "check", "severity", "detail"]

#: Every check name with a one-line description (used by the CLI and report).
CHECK_DESCRIPTIONS = {
    "missing_label": "Image has no label file (YOLO)",
    "empty_label": "Label file exists but is empty",
    "orphan_label": "Label without a matching image",
    "malformed_line": "Annotation that cannot be parsed",
    "unknown_class": "Class id not in the class list",
    "missing_image": "Image listed in COCO JSON but not on disk",
    "unreadable_image": "Image file cannot be opened",
    "out_of_bounds": "Box extends outside the image",
    "zero_size": "Box with zero or negative width/height",
    "tiny_box": "Box smaller than the minimum size",
    "duplicate": "Same-class boxes that overlap almost completely",
    "unannotated_image": "Image without any annotation",
}


def _fmt_box(r) -> str:
    return f"[{r.x_min:.1f}, {r.y_min:.1f}, {r.w:.1f}, {r.h:.1f}]"


def _cls(r) -> str:
    return r.class_name if isinstance(r.class_name, str) else f"class {int(r.class_id)}"


def check_out_of_bounds(ds: Dataset, tol: float = 1.0) -> list[dict]:
    """Boxes that leave the image by more than ``tol`` pixels on any side."""
    a = ds.annotations.dropna(subset=["width", "height", "x_min"])
    bad = (
        (a.x_min < -tol)
        | (a.y_min < -tol)
        | (a.x_min + a.w > a.width + tol)
        | (a.y_min + a.h > a.height + tol)
    )
    return [
        issue(r.file_name, "out_of_bounds", "error", f"{_cls(r)} box {_fmt_box(r)} outside {int(r.width)}x{int(r.height)}")
        for r in a[bad].itertuples()
    ]


def check_zero_size(ds: Dataset) -> list[dict]:
    a = ds.annotations.dropna(subset=["w", "h"])
    return [
        issue(r.file_name, "zero_size", "error", f"{_cls(r)} box {_fmt_box(r)} has zero/negative size")
        for r in a[(a.w <= 0) | (a.h <= 0)].itertuples()
    ]


def check_tiny_boxes(ds: Dataset, min_size: float = 4.0) -> list[dict]:
    """Positive but very small boxes (often click mistakes)."""
    a = ds.annotations.dropna(subset=["w", "h"])
    tiny = (a.w > 0) & (a.h > 0) & ((a.w < min_size) | (a.h < min_size))
    return [
        issue(r.file_name, "tiny_box", "warning", f"{_cls(r)} box {_fmt_box(r)} smaller than {min_size:g}px")
        for r in a[tiny].itertuples()
    ]


def iou_matrix(boxes: np.ndarray) -> np.ndarray:
    """Pairwise IoU for an (N, 4) array of x, y, w, h boxes."""
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    ix = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
    iy = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
    inter = ix * iy
    area = np.clip(boxes[:, 2], 0, None) * np.clip(boxes[:, 3], 0, None)
    union = area[:, None] + area[None] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def check_duplicates(ds: Dataset, iou_thr: float = 0.95) -> list[dict]:
    """Same-image, same-class box pairs with IoU >= ``iou_thr`` (1.0 = exact duplicate)."""
    out: list[dict] = []
    a = ds.annotations.dropna(subset=["x_min", "y_min", "w", "h"])
    for (fname, _cid), g in a.groupby(["file_name", "class_id"], sort=True):
        if len(g) < 2:
            continue
        boxes = g[["x_min", "y_min", "w", "h"]].to_numpy(float)
        iou = iou_matrix(boxes)
        rows = list(g.itertuples())
        for i, j in zip(*np.triu_indices(len(g), k=1)):
            exact = np.allclose(boxes[i], boxes[j], atol=1e-6)
            if exact or iou[i, j] >= iou_thr:
                kind = "exact duplicate" if exact else f"near duplicate (IoU={iou[i, j]:.3f})"
                out.append(issue(fname, "duplicate", "error" if exact else "warning", f"{_cls(rows[i])} {kind}: {_fmt_box(rows[i])} vs {_fmt_box(rows[j])}"))
    return out


def check_unannotated(ds: Dataset) -> list[dict]:
    """Images with zero boxes. Skips those already reported as missing/empty label."""
    already = {i["file_name"] for i in ds.load_issues if i["check"] in {"missing_label", "empty_label"}}
    has_box = set(ds.annotations.file_name)
    return [
        issue(f, "unannotated_image", "warning", "no annotations (background image or forgotten?)")
        for f in ds.images.file_name
        if f not in has_box and f not in already
    ]


def run_all_checks(
    ds: Dataset,
    *,
    bounds_tol: float = 1.0,
    min_box_size: float = 4.0,
    dup_iou: float = 0.95,
) -> pd.DataFrame:
    """Run every check and return one issues DataFrame (sorted by severity, file)."""
    found = list(ds.load_issues)
    found += check_out_of_bounds(ds, tol=bounds_tol)
    found += check_zero_size(ds)
    found += check_tiny_boxes(ds, min_size=min_box_size)
    found += check_duplicates(ds, iou_thr=dup_iou)
    found += check_unannotated(ds)
    df = pd.DataFrame(found, columns=ISSUE_COLUMNS)
    if df.empty:
        return df
    sev_order = df.severity.map({"error": 0, "warning": 1}).fillna(2)
    return (
        df.assign(_s=sev_order)
        .sort_values(["_s", "check", "file_name"], kind="stable")
        .drop(columns="_s")
        .reset_index(drop=True)
    )


def summarize(issues: pd.DataFrame) -> pd.DataFrame:
    """Counts per check and severity: columns check, severity, count, description."""
    if issues.empty:
        return pd.DataFrame(columns=["check", "severity", "count", "description"])
    s = issues.groupby(["check", "severity"]).size().reset_index(name="count")
    s["description"] = s.check.map(CHECK_DESCRIPTIONS).fillna("")
    return s.sort_values("count", ascending=False).reset_index(drop=True)


def write_issues_csv(issues: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    issues.to_csv(path, index=False)
    return path
