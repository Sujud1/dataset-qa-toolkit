"""Pre-annotation tests run offline: a fake detector stands in for YuNet.

The real-model test runs only when the YuNet model is already cached (or
DATASET_QA_YUNET points at it) so CI never needs the network.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dataset_qa import preannotate as pa
from dataset_qa.loaders import load_coco


def fake_detector(img: np.ndarray):
    h, w = img.shape[:2]
    return [
        (w * 0.25, h * 0.25, w * 0.5, h * 0.5, 0.9),  # kept
        (-10, -10, 40, 40, 0.95),  # clipped to 30x30
        (5, 5, 50, 50, 0.3),  # below score threshold
        (1, 1, 4, 4, 0.99),  # too small
    ]


@pytest.fixture
def images(tmp_path):
    d = tmp_path / "imgs"
    (d / "sub").mkdir(parents=True)
    Image.new("RGB", (200, 100), "white").save(d / "a.jpg")
    Image.new("RGB", (120, 120), "white").save(d / "sub" / "b.png")
    (d / "notes.txt").write_text("not an image")
    return d


def test_preannotate_writes_draft_coco(images, tmp_path):
    out = tmp_path / "drafts.json"
    coco = pa.preannotate(images, out, detector=fake_detector, score_thr=0.5, preview_dir=tmp_path / "prev")
    assert json.loads(out.read_text()) == coco
    assert [i["file_name"] for i in coco["images"]] == ["a.jpg", "sub/b.png"]
    assert coco["categories"] == [{"id": 0, "name": "face"}]
    assert len(coco["annotations"]) == 4  # 2 per image
    for a in coco["annotations"]:
        assert a["draft"] is True and 0.5 <= a["score"] <= 1
        x, y, w, h = a["bbox"]
        assert x >= 0 and y >= 0 and w >= 8 and h >= 8
    clipped = [a for a in coco["annotations"] if a["bbox"][:2] == [0, 0]]
    assert clipped and clipped[0]["bbox"][2:] == [30, 30]
    assert (tmp_path / "prev" / "a.jpg").is_file()
    assert (tmp_path / "prev" / "sub" / "b.jpg").is_file()


def test_output_loads_with_coco_loader(images, tmp_path):
    out = tmp_path / "drafts.json"
    pa.preannotate(images, out, detector=fake_detector, score_thr=0.5)
    ds = load_coco(out, images)
    assert len(ds.annotations) == 4
    assert set(ds.annotations.class_name) == {"face"}
    assert ds.load_issues == []


def test_blank_image_with_no_faces(images, tmp_path):
    coco = pa.preannotate(images, tmp_path / "d.json", detector=lambda img: [])
    assert len(coco["images"]) == 2 and coco["annotations"] == []


def test_unknown_detector(images, tmp_path):
    with pytest.raises(ValueError):
        pa.preannotate(images, tmp_path / "d.json", detector="mtcnn")


def test_model_path_must_exist(tmp_path):
    with pytest.raises(FileNotFoundError):
        pa.ensure_yunet_model(tmp_path / "nope.onnx")


def test_haar_on_opencv5_gives_clear_error():
    import cv2

    if hasattr(cv2, "CascadeClassifier"):
        det = pa.haar_detector()
        assert det(np.full((64, 64, 3), 255, np.uint8)) == []
    else:
        with pytest.raises(RuntimeError, match="yunet"):
            pa.haar_detector()


def _cached_model():
    p = os.environ.get("DATASET_QA_YUNET") or str(pa.cache_dir() / pa.YUNET_FILE)
    return p if os.path.isfile(p) else None


@pytest.mark.skipif(_cached_model() is None, reason="YuNet model not cached (offline run)")
def test_yunet_on_blank_image_finds_nothing():
    det = pa.yunet_detector(_cached_model())
    assert det(np.full((240, 320, 3), 255, np.uint8)) == []


SAMPLE_PHOTOS = Path(__file__).resolve().parents[1] / "data" / "sample" / "unlabeled"


@pytest.mark.skipif(_cached_model() is None or not (SAMPLE_PHOTOS / "apollo11_crew.jpg").is_file(), reason="needs cached model + sample photos")
def test_yunet_finds_the_apollo_crew(tmp_path):
    coco = pa.preannotate(SAMPLE_PHOTOS, tmp_path / "d.json", model_path=_cached_model())
    per_image = {i["file_name"]: 0 for i in coco["images"]}
    names = {i["id"]: i["file_name"] for i in coco["images"]}
    for a in coco["annotations"]:
        per_image[names[a["image_id"]]] += 1
    assert per_image["apollo11_crew.jpg"] == 3
