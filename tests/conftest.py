"""Tiny datasets built in tmp_path so tests never depend on data/sample."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

W, H = 100, 80
CLASSES = ["cat", "dog"]


def _img(path: Path, size=(W, H)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (120, 120, 120)).save(path)


def write_coco(root: Path, images: dict[str, list[tuple[int, list[float]]]], classes=CLASSES) -> Path:
    """images: file_name -> [(category_id, [x, y, w, h]), ...]"""
    coco = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for i, c in enumerate(classes)]}
    aid = 1
    for iid, (name, anns) in enumerate(images.items(), start=1):
        _img(root / "images" / name)
        coco["images"].append({"id": iid, "file_name": name, "width": W, "height": H})
        for cid, bbox in anns:
            coco["annotations"].append({"id": aid, "image_id": iid, "category_id": cid, "bbox": bbox, "area": bbox[2] * bbox[3], "iscrowd": 0})
            aid += 1
    p = root / "annotations.json"
    p.write_text(json.dumps(coco), encoding="utf-8")
    return p


def write_yolo(root: Path, labels: dict[str, list[str] | None], classes=CLASSES) -> Path:
    """labels: image file name -> list of label lines, or None for 'no label file'."""
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    for name, lines in labels.items():
        _img(root / "images" / name)
        if lines is not None:
            lbl = root / "labels" / Path(name).with_suffix(".txt")
            lbl.parent.mkdir(parents=True, exist_ok=True)
            lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return root


@pytest.fixture
def clean_coco(tmp_path: Path) -> Path:
    """A valid COCO dataset: 4 images, 2 classes, no issues."""
    write_coco(
        tmp_path,
        {
            "a.jpg": [(0, [10, 10, 30, 20]), (1, [50, 40, 20, 30])],
            "b.jpg": [(0, [0, 0, 40, 40])],
            "c.jpg": [(1, [60, 10, 30, 30])],
            "d.jpg": [(0, [20, 20, 50, 50])],
        },
    )
    return tmp_path


@pytest.fixture
def dirty_yolo(tmp_path: Path) -> Path:
    """A YOLO dataset with one of every problem."""
    write_yolo(
        tmp_path,
        {
            "ok.jpg": ["0 0.5 0.5 0.2 0.25"],
            "oob.jpg": ["0 0.95 0.5 0.3 0.2"],  # right edge at 1.1 * W
            "zero.jpg": ["1 0.5 0.5 0.0 0.2"],
            "dup.jpg": ["0 0.3 0.3 0.2 0.2", "0 0.3 0.3 0.2 0.2"],
            "empty.jpg": [],
            "nolabel.jpg": None,
            "bad.jpg": ["0 0.5 0.5 0.1", "5 0.5 0.5 0.1 0.1"],
        },
    )
    (tmp_path / "labels" / "ghost.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    return tmp_path
