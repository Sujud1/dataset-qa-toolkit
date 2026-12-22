"""COCO <-> YOLO conversion, working through the canonical :class:`Dataset`.

Any loaded dataset can be written in either format, so conversion is just
``load_dataset(src)`` followed by :func:`write_yolo` or :func:`write_coco`.

YOLO needs contiguous class ids ``0..n-1``; COCO category ids (often 1-based or
sparse) are remapped in sorted order and the mapping is returned.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .loaders import load_coco, load_yolo
from .schema import Dataset


@dataclass
class ConvertResult:
    out: Path
    n_images: int
    n_boxes: int
    skipped: int  # boxes dropped (zero size / unknown image size)
    clipped: int  # boxes clipped to the image
    class_map: dict[int, int]  # source class id -> written class id


def _clip_box(x, y, w, h, W, H):
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(W), x + w), min(float(H), y + h)
    return x0, y0, x1 - x0, y1 - y0


def _prepare_boxes(ds: Dataset, clip: bool):
    """Yield (file_name, class_id, x, y, w, h) for writable boxes + counters."""
    out, skipped, clipped = [], 0, 0
    for r in ds.annotations.itertuples():
        vals = (r.x_min, r.y_min, r.w, r.h)
        if any(np.isnan(v) for v in vals) or r.w <= 0 or r.h <= 0:
            skipped += 1
            continue
        x, y, w, h = vals
        if clip and not np.isnan(r.width):
            if x < 0 or y < 0 or x + w > r.width or y + h > r.height:
                clipped += 1
                x, y, w, h = _clip_box(x, y, w, h, r.width, r.height)
                if w <= 0 or h <= 0:
                    skipped += 1
                    continue
        out.append((r.file_name, int(r.class_id), x, y, w, h))
    return out, skipped, clipped


def all_class_ids(ds: Dataset) -> list[int]:
    ids = set(ds.classes) | {int(c) for c in ds.annotations.class_id.dropna().unique()}
    return sorted(ids)


def _copy_images(ds: Dataset, dst: Path) -> None:
    if ds.images_dir is None:
        return
    for name in ds.images.file_name:
        src = Path(ds.images_dir) / name
        if src.is_file():
            target = dst / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.resolve() != src.resolve():
                shutil.copy2(src, target)


# --------------------------------------------------------------------------- writers
def write_yolo(
    ds: Dataset,
    out_dir: str | Path,
    *,
    clip: bool = True,
    copy_images: bool = True,
    class_ids: list[int] | None = None,
) -> ConvertResult:
    """Write ``out_dir/labels/*.txt``, ``out_dir/classes.txt`` (and ``images/`` if copy_images).

    ``class_ids`` fixes the id order (e.g. to keep train/val consistent); by default
    all known class ids of ``ds`` are used, sorted.
    """
    out_dir = Path(out_dir)
    labels = out_dir / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    ids = class_ids if class_ids is not None else all_class_ids(ds)
    cmap = {cid: i for i, cid in enumerate(ids)}
    names = [ds.classes.get(cid, f"class_{cid}") for cid in ids]
    (out_dir / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")

    boxes, skipped, clipped = _prepare_boxes(ds, clip)
    sizes = {r.file_name: (r.width, r.height) for r in ds.images.itertuples()}
    lines: dict[str, list[str]] = {f: [] for f in ds.images.file_name}
    for fname, cid, x, y, w, h in boxes:
        W, H = sizes[fname]
        if np.isnan(W) or np.isnan(H) or W <= 0 or H <= 0:
            skipped += 1
            continue
        lines[fname].append(f"{cmap[cid]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
    for fname, ls in lines.items():
        p = (labels / fname).with_suffix(".txt")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(ls) + ("\n" if ls else ""), encoding="utf-8")
    if copy_images:
        _copy_images(ds, out_dir / "images")
    n_boxes = sum(len(v) for v in lines.values())
    return ConvertResult(out_dir, len(lines), n_boxes, skipped, clipped, cmap)


def to_coco_dict(ds: Dataset, *, clip: bool = False) -> tuple[dict, int, int]:
    """Build a COCO dict; returns (coco, skipped, clipped)."""
    boxes, skipped, clipped = _prepare_boxes(ds, clip)
    imgs = ds.images.reset_index(drop=True)
    img_ids = {f: i for i, f in enumerate(imgs.file_name, start=1)}
    coco = {
        "info": {"description": "converted by dataset-qa-toolkit"},
        "images": [
            {
                "id": img_ids[r.file_name],
                "file_name": r.file_name,
                "width": None if np.isnan(r.width) else int(r.width),
                "height": None if np.isnan(r.height) else int(r.height),
            }
            for r in imgs.itertuples()
        ],
        "annotations": [],
        "categories": [{"id": cid, "name": ds.classes.get(cid, f"class_{cid}")} for cid in all_class_ids(ds)],
    }
    for k, (fname, cid, x, y, w, h) in enumerate(boxes, start=1):
        coco["annotations"].append(
            {
                "id": k,
                "image_id": img_ids[fname],
                "category_id": cid,
                "bbox": [round(x, 3), round(y, 3), round(w, 3), round(h, 3)],
                "area": round(w * h, 3),
                "iscrowd": 0,
            }
        )
    return coco, skipped, clipped


def write_coco(ds: Dataset, out_dir: str | Path, *, clip: bool = False, copy_images: bool = True, json_name: str = "annotations.json") -> ConvertResult:
    """Write ``out_dir/annotations.json`` (and ``images/`` if copy_images)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coco, skipped, clipped = to_coco_dict(ds, clip=clip)
    (out_dir / json_name).write_text(json.dumps(coco, indent=1), encoding="utf-8")
    if copy_images:
        _copy_images(ds, out_dir / "images")
    ids = all_class_ids(ds)
    return ConvertResult(out_dir, len(coco["images"]), len(coco["annotations"]), skipped, clipped, {c: c for c in ids})


# --------------------------------------------------------------------------- shortcuts
def coco_to_yolo(json_path, images_dir, out_dir, **kw) -> ConvertResult:
    return write_yolo(load_coco(json_path, images_dir), out_dir, **kw)


def yolo_to_coco(images_dir, labels_dir, out_dir, classes=None, **kw) -> ConvertResult:
    return write_coco(load_yolo(images_dir, labels_dir, classes), out_dir, **kw)


def convert(ds: Dataset, to: str, out_dir, **kw) -> ConvertResult:
    if to == "yolo":
        return write_yolo(ds, out_dir, **kw)
    if to == "coco":
        return write_coco(ds, out_dir, **kw)
    raise ValueError(f"unknown target format {to!r} (use yolo or coco)")
