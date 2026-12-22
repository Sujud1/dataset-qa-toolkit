import json

import numpy as np
import pytest

from dataset_qa.convert import coco_to_yolo, convert, to_coco_dict, write_coco, write_yolo, yolo_to_coco
from dataset_qa.loaders import load_dataset

from .conftest import write_coco as make_coco
from .conftest import write_yolo as make_yolo


def _boxes(ds):
    a = ds.annotations.sort_values(["file_name", "x_min", "y_min"])
    return a[["file_name", "class_id", "x_min", "y_min", "w", "h"]].reset_index(drop=True)


def test_coco_yolo_coco_round_trip(clean_coco, tmp_path):
    src = load_dataset(clean_coco)
    r1 = coco_to_yolo(clean_coco / "annotations.json", clean_coco / "images", tmp_path / "yolo")
    assert r1.n_boxes == 5 and r1.skipped == 0
    assert (tmp_path / "yolo" / "images" / "a.jpg").is_file()
    assert (tmp_path / "yolo" / "classes.txt").read_text().split() == ["cat", "dog"]
    r2 = yolo_to_coco(tmp_path / "yolo" / "images", tmp_path / "yolo" / "labels", tmp_path / "coco")
    back = load_dataset(tmp_path / "coco")
    a, b = _boxes(src), _boxes(back)
    assert list(a.file_name) == list(b.file_name)
    assert list(a.class_id) == list(b.class_id)
    np.testing.assert_allclose(a[["x_min", "y_min", "w", "h"]], b[["x_min", "y_min", "w", "h"]], atol=0.01)
    assert back.classes == {0: "cat", 1: "dog"}
    assert r2.n_images == 4


def test_sparse_coco_ids_are_remapped_for_yolo(tmp_path):
    make_coco(tmp_path / "src", {"a.jpg": [(3, [10, 10, 20, 20]), (7, [50, 40, 10, 10])]}, classes=[])
    coco = json.loads((tmp_path / "src" / "annotations.json").read_text())
    coco["categories"] = [{"id": 3, "name": "face"}, {"id": 7, "name": "hand"}]
    (tmp_path / "src" / "annotations.json").write_text(json.dumps(coco))
    r = write_yolo(load_dataset(tmp_path / "src"), tmp_path / "out", copy_images=False)
    assert r.class_map == {3: 0, 7: 1}
    lines = (tmp_path / "out" / "labels" / "a.txt").read_text().split("\n")
    assert lines[0].startswith("0 ") and lines[1].startswith("1 ")
    assert not (tmp_path / "out" / "images").exists()


def test_clip_and_skip_invalid(tmp_path):
    make_coco(tmp_path / "src", {"a.jpg": [(0, [90, 70, 20, 20]), (0, [5, 5, 0, 10]), (1, [200, 200, 5, 5])]})
    ds = load_dataset(tmp_path / "src")
    r = write_yolo(ds, tmp_path / "y", copy_images=False)
    assert r.clipped == 2  # partly outside + fully outside
    assert r.skipped == 2  # zero size + fully outside (nothing left after clipping)
    (line,) = (tmp_path / "y" / "labels" / "a.txt").read_text().strip().split("\n")
    cid, cx, cy, w, h = line.split()
    assert float(w) == pytest.approx(10 / 100) and float(h) == pytest.approx(10 / 80)
    # without clipping COCO keeps the box as is
    coco, skipped, clipped = to_coco_dict(ds, clip=False)
    assert clipped == 0 and skipped == 1
    assert coco["annotations"][0]["bbox"] == [90, 70, 20, 20]


def test_empty_images_get_empty_label_files(tmp_path):
    make_coco(tmp_path / "src", {"a.jpg": [(0, [1, 1, 5, 5])], "bg.jpg": []})
    write_yolo(load_dataset(tmp_path / "src"), tmp_path / "y", copy_images=False)
    assert (tmp_path / "y" / "labels" / "bg.txt").read_text() == ""


def test_convert_dispatch(clean_coco, tmp_path):
    ds = load_dataset(clean_coco)
    assert convert(ds, "coco", tmp_path / "c", copy_images=False).n_boxes == 5
    with pytest.raises(ValueError):
        convert(ds, "voc", tmp_path / "x")


def test_yolo_to_coco_keeps_images_without_boxes(tmp_path):
    make_yolo(tmp_path / "src", {"a.jpg": ["0 0.5 0.5 0.2 0.2"], "b.jpg": []})
    write_coco(load_dataset(tmp_path / "src"), tmp_path / "c", copy_images=False)
    coco = json.loads((tmp_path / "c" / "annotations.json").read_text())
    assert len(coco["images"]) == 2 and len(coco["annotations"]) == 1
    assert {c["name"] for c in coco["categories"]} == {"cat", "dog"}


def test_boxes_inside_are_not_counted_as_clipped(tmp_path):
    # float boxes where (x + w) - x != w in binary floating point
    make_coco(tmp_path / "src", {"a.jpg": [(0, [10.1, 20.3, 33.7, 41.9]), (1, [0.3, 0.7, 60.9, 12.1])]})
    r = write_yolo(load_dataset(tmp_path / "src"), tmp_path / "y", copy_images=False)
    assert r.clipped == 0 and r.skipped == 0 and r.n_boxes == 2
