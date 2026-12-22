import json

import pytest

from dataset_qa.loaders import detect_format, load_coco, load_dataset, load_yolo, read_classes
from dataset_qa.schema import COLUMNS

from .conftest import H, W, write_coco, write_yolo


def test_load_coco_basic(clean_coco):
    ds = load_dataset(clean_coco)
    assert ds.fmt == "coco"
    assert list(ds.df.columns) == COLUMNS
    assert len(ds.annotations) == 5
    assert len(ds.images) == 4
    assert ds.classes == {0: "cat", 1: "dog"}
    row = ds.annotations[ds.annotations.file_name == "b.jpg"].iloc[0]
    assert (row.x_min, row.y_min, row.w, row.h) == (0, 0, 40, 40)
    assert row.class_name == "cat"
    assert ds.load_issues == []


def test_coco_image_without_annotations_is_kept(tmp_path):
    write_coco(tmp_path, {"a.jpg": [(0, [1, 1, 5, 5])], "empty.jpg": []})
    ds = load_dataset(tmp_path)
    assert set(ds.images.file_name) == {"a.jpg", "empty.jpg"}
    assert len(ds.annotations) == 1


def test_coco_bad_annotations_become_issues(tmp_path):
    p = write_coco(tmp_path, {"a.jpg": [(0, [1, 1, 5, 5])]})
    coco = json.loads(p.read_text())
    coco["annotations"] += [
        {"id": 10, "image_id": 1, "category_id": 9, "bbox": [1, 1, 2, 2]},
        {"id": 11, "image_id": 1, "category_id": 0, "bbox": [1, 2]},
        {"id": 12, "image_id": 99, "category_id": 0, "bbox": [1, 1, 2, 2]},
    ]
    coco["images"].append({"id": 2, "file_name": "gone.jpg", "width": W, "height": H})
    p.write_text(json.dumps(coco))
    ds = load_coco(p, tmp_path / "images")
    checks = sorted(i["check"] for i in ds.load_issues)
    assert checks == ["malformed_line", "missing_image", "orphan_label", "unknown_class"]


def test_load_yolo_converts_to_pixels(tmp_path):
    write_yolo(tmp_path, {"a.jpg": ["1 0.5 0.5 0.2 0.5"]})
    ds = load_dataset(tmp_path)
    assert ds.fmt == "yolo"
    r = ds.annotations.iloc[0]
    assert r.class_name == "dog"
    assert r.w == pytest.approx(0.2 * W)
    assert r.h == pytest.approx(0.5 * H)
    assert r.x_min == pytest.approx(0.4 * W)
    assert r.y_min == pytest.approx(0.25 * H)


def test_yolo_load_issues(dirty_yolo):
    ds = load_yolo(dirty_yolo / "images", dirty_yolo / "labels")
    by_check = {}
    for i in ds.load_issues:
        by_check.setdefault(i["check"], set()).add(i["file_name"])
    assert by_check["missing_label"] == {"nolabel.jpg"}
    assert by_check["empty_label"] == {"empty.jpg"}
    assert by_check["malformed_line"] == {"bad.jpg"}
    assert by_check["unknown_class"] == {"bad.jpg"}
    assert by_check["orphan_label"] == {"ghost.txt"}
    # every image appears, even those without boxes
    assert len(ds.images) == 7


def test_yolo_nested_split_folders(tmp_path):
    write_yolo(tmp_path, {"train/a.jpg": ["0 0.5 0.5 0.1 0.1"], "val/b.jpg": ["1 0.5 0.5 0.1 0.1"]})
    ds = load_dataset(tmp_path)
    assert set(ds.annotations.file_name) == {"train/a.jpg", "val/b.jpg"}
    assert ds.load_issues == []


def test_read_classes_yaml(tmp_path):
    p = tmp_path / "data.yaml"
    p.write_text("path: .\nnames:\n  0: face\n  1: mask\n")
    assert read_classes(p) == {0: "face", 1: "mask"}
    p.write_text("names: ['a', 'b']\n")
    assert read_classes(p) == {0: "a", 1: "b"}
    p.write_text("names:\n  - x\n  - y\nnc: 2\n")
    assert read_classes(p) == {0: "x", 1: "y"}


def test_detect_format(tmp_path, clean_coco):
    assert detect_format(clean_coco) == "coco"
    assert detect_format(clean_coco / "annotations.json") == "coco"
    with pytest.raises(ValueError):
        detect_format(tmp_path / "nothing")
