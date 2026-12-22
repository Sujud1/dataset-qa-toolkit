import json

import pytest

from dataset_qa.loaders import load_dataset
from dataset_qa.metrics import box_table, compute_metrics, size_bucket

from .conftest import write_coco


def test_size_bucket():
    assert size_bucket(31 * 31) == "small"
    assert size_bucket(32 * 32) == "medium"
    assert size_bucket(96 * 96) == "large"


def test_basic_counts(clean_coco):
    m = compute_metrics(load_dataset(clean_coco))
    assert m.n_images == 4
    assert m.n_annotations == 5
    assert m.n_classes == 2
    cc = m.class_counts.set_index("class_name")
    assert cc.loc["cat", "count"] == 3
    assert cc.loc["dog", "count"] == 2
    assert cc["share"].sum() == pytest.approx(1.0)
    assert cc.loc["cat", "images"] == 3
    assert m.per_image["a.jpg"] == 2
    assert m.imbalance_ratio == pytest.approx(1.5)
    json.dumps(m.to_dict())  # serialisable


def test_box_geometry(tmp_path):
    write_coco(tmp_path, {"a.jpg": [(0, [0, 0, 50, 40]), (0, [0, 0, 0, 10])]})
    b = box_table(load_dataset(tmp_path))
    assert len(b) == 1  # zero-size box dropped
    r = b.iloc[0]
    assert r.aspect == pytest.approx(1.25)
    assert r.rel_area == pytest.approx(2000 / 8000)
    assert (r.cx_rel, r.cy_rel) == (pytest.approx(0.25), pytest.approx(0.25))
    assert r.size_bucket == "medium"


def test_imbalance_and_gap_warnings(tmp_path):
    imgs = {f"i{k}.jpg": [(0, [1, 1, 10, 10])] for k in range(30)}
    imgs["x.jpg"] = [(1, [1, 1, 10, 10])]
    write_coco(tmp_path, imgs, classes=["common", "rare", "never"])
    m = compute_metrics(load_dataset(tmp_path), imbalance_threshold=10, min_samples=5)
    text = " ".join(m.warnings)
    assert "imbalance" in text.lower() and "'common'" in text and "'rare'" in text
    assert "'rare' has only 1" in text
    assert "'never' has no annotations" in text
    assert "No medium objects" in text and "No large objects" in text
    assert m.imbalance_ratio == pytest.approx(30.0)


def test_unknown_class_ids_do_not_drive_imbalance(tmp_path):
    imgs = {f"i{k}.jpg": [(0, [1, 1, 50, 50]), (1, [60, 1, 30, 30])] for k in range(12)}
    write_coco(tmp_path, imgs)
    import json

    p = tmp_path / "annotations.json"
    coco = json.loads(p.read_text())
    coco["annotations"].append({"id": 999, "image_id": 1, "category_id": 7, "bbox": [1, 1, 5, 5]})
    p.write_text(json.dumps(coco))
    m = compute_metrics(load_dataset(tmp_path), min_samples=1)
    assert m.imbalance_ratio == pytest.approx(1.0)
    assert "class_7" in set(m.class_counts.class_name)


def test_no_warning_when_balanced(clean_coco):
    m = compute_metrics(load_dataset(clean_coco), min_samples=1)
    assert not any("imbalance" in w.lower() for w in m.warnings)


def test_unannotated_share_warning(tmp_path):
    write_coco(tmp_path, {"a.jpg": [(0, [1, 1, 50, 50])], "b.jpg": [], "c.jpg": []})
    m = compute_metrics(load_dataset(tmp_path), min_samples=1)
    assert m.n_unannotated == 2
    assert m.per_image["b.jpg"] == 0
    assert any("have no annotations" in w for w in m.warnings)
