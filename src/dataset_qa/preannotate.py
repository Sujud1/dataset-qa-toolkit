"""Pre-annotation: run a pretrained face detector and save draft boxes as COCO.

Detectors (all from OpenCV, no deep-learning framework needed):

* ``yunet`` (default) - OpenCV's DNN face detector ``cv2.FaceDetectorYN``.
  The ONNX model (~230 KB) is downloaded once from the OpenCV model zoo into
  a cache folder and verified by SHA-256; pass ``model_path`` to use a local copy.
* ``haar`` - the classic Haar cascade bundled with OpenCV **4.x**
  (``cv2.CascadeClassifier`` is gone from OpenCV 5). It has no confidence
  score, so every box gets ``score = 1.0``.

Every written annotation has ``"draft": true`` and a ``score`` so a labeling
tool (CVAT, Label Studio, ...) can import them for human review.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .loaders import list_images

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

#: A detector takes a BGR image and returns a list of (x, y, w, h, score).
Detector = Callable[[np.ndarray], list[tuple[float, float, float, float, float]]]


def _cv2():
    import cv2

    try:  # silence OpenCV's backend chatter
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    return cv2


def cache_dir() -> Path:
    d = os.environ.get("DATASET_QA_CACHE")
    return Path(d) if d else Path.home() / ".cache" / "dataset-qa-toolkit"


def ensure_yunet_model(model_path: str | Path | None = None) -> Path:
    """Return a path to the YuNet model, downloading and verifying it if needed."""
    if model_path:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    p = cache_dir() / YUNET_FILE
    if p.is_file() and _sha256(p) == YUNET_SHA256:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(YUNET_URL, headers={"User-Agent": "dataset-qa-toolkit"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if hashlib.sha256(data).hexdigest() != YUNET_SHA256:
        raise RuntimeError("downloaded YuNet model failed the SHA-256 check")
    tmp = p.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(p)
    return p


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def yunet_detector(model_path: str | Path | None = None, score_thr: float = 0.6, nms_thr: float = 0.3) -> Detector:
    cv2 = _cv2()
    if not hasattr(cv2, "FaceDetectorYN"):
        raise RuntimeError("cv2.FaceDetectorYN not available; install opencv-python>=4.8")
    model = ensure_yunet_model(model_path)
    det = cv2.FaceDetectorYN.create(str(model), "", (320, 320), score_thr, nms_thr, 5000)

    def detect(img: np.ndarray):
        h, w = img.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is None:
            return []
        return [(float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])) for f in faces]

    return detect


def haar_detector(min_size: int = 24) -> Detector:
    cv2 = _cv2()
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            f"Haar cascades are not available in OpenCV {cv2.__version__} "
            "(removed in OpenCV 5). Use --detector yunet or install opencv-python<5."
        )
    xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    clf = cv2.CascadeClassifier(str(xml))

    def detect(img: np.ndarray):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        boxes = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
        return [(float(x), float(y), float(w), float(h), 1.0) for x, y, w, h in boxes]

    return detect


def make_detector(name: str = "yunet", *, model_path=None, score_thr: float = 0.6) -> Detector:
    if name == "yunet":
        return yunet_detector(model_path, score_thr=score_thr)
    if name == "haar":
        return haar_detector()
    raise ValueError(f"unknown detector {name!r} (use yunet or haar)")


def _clip(x, y, w, h, W, H):
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(W), x + w), min(float(H), y + h)
    return x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)


def preannotate(
    images_dir: str | Path,
    out_json: str | Path,
    *,
    detector: str | Detector = "yunet",
    model_path: str | Path | None = None,
    score_thr: float = 0.6,
    min_size: float = 8.0,
    category: str = "face",
    preview_dir: str | Path | None = None,
) -> dict:
    """Detect faces in every image under ``images_dir`` and write a draft COCO JSON.

    ``detector`` is ``"yunet"``, ``"haar"`` or any callable following :data:`Detector`.
    Boxes are clipped to the image; those below ``score_thr`` or smaller than
    ``min_size`` px are dropped. ``preview_dir`` optionally receives JPEGs with
    the draft boxes drawn. Returns the COCO dict.
    """
    cv2 = _cv2()
    images_dir, out_json = Path(images_dir), Path(out_json)
    detect = detector if callable(detector) else make_detector(detector, model_path=model_path, score_thr=score_thr)
    det_name = detector if isinstance(detector, str) else getattr(detector, "__name__", "custom")

    coco = {
        "info": {"description": f"draft face boxes from dataset-qa-toolkit ({det_name})", "draft": True},
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": category}],
    }
    if preview_dir:
        preview_dir = Path(preview_dir)
        preview_dir.mkdir(parents=True, exist_ok=True)

    ann_id = 1
    for img_id, path in enumerate(list_images(images_dir), start=1):
        img = cv2.imread(str(path))
        if img is None:
            continue
        H, W = img.shape[:2]
        rel = path.relative_to(images_dir).as_posix()
        coco["images"].append({"id": img_id, "file_name": rel, "width": W, "height": H})
        for x, y, w, h, score in detect(img):
            if score < score_thr:
                continue
            x, y, w, h = _clip(x, y, w, h, W, H)
            if w < min_size or h < min_size:
                continue
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 0,
                    "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                    "area": round(w * h, 1),
                    "iscrowd": 0,
                    "score": round(float(score), 4),
                    "draft": True,
                }
            )
            ann_id += 1
            if preview_dir:
                t = max(2, round(max(W, H) / 250))
                cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (224, 125, 37), t)
                cv2.putText(img, f"{category} {score:.2f}", (int(x), max(12, int(y) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t / 2, (224, 125, 37), max(1, t // 2), cv2.LINE_AA)
        if preview_dir:
            target = preview_dir / Path(rel).with_suffix(".jpg")
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), img)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(coco, indent=1), encoding="utf-8")
    return coco
