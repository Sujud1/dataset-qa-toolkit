"""Load COCO JSON and YOLO txt datasets into one canonical DataFrame.

See :mod:`dataset_qa.schema` for the column layout. Loaders never raise on bad
annotations; they record them in ``Dataset.load_issues`` so that
:mod:`dataset_qa.checks` can report them together with everything else.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image

from .schema import IMAGE_EXTS, Dataset, issue, make_frame


# --------------------------------------------------------------------------- helpers
def image_size(path: Path) -> tuple[int, int] | None:
    """(width, height) read from the image header, or None if unreadable."""
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def list_images(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file())


def read_classes(path: Path) -> dict[int, str]:
    """Read class names from ``classes.txt`` (one per line) or a YOLO ``data.yaml``."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        return _classes_from_yaml(text)
    names = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return dict(enumerate(names))


def _classes_from_yaml(text: str) -> dict[int, str]:
    """Minimal parser for the ``names:`` key of a YOLO data.yaml (list or mapping)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if not ln.strip().startswith("names:"):
            continue
        rest = ln.split(":", 1)[1].strip()
        if rest.startswith("["):  # names: [a, b, c]
            items = [s.strip().strip("'\"") for s in rest.strip("[]").split(",") if s.strip()]
            return dict(enumerate(items))
        out: dict[int, str] = {}
        idx = 0
        for sub in lines[i + 1 :]:
            if not sub.startswith((" ", "\t")) or not sub.strip():
                if sub.strip():
                    break
                continue
            s = sub.strip()
            if s.startswith("- "):  # list form
                out[idx] = s[2:].strip().strip("'\"")
                idx += 1
            elif ":" in s:  # mapping form  0: face
                k, v = s.split(":", 1)
                out[int(k.strip())] = v.strip().strip("'\"")
        return out
    raise ValueError("no 'names:' key found in YAML")


def _find_classes_file(*dirs: Path) -> Path | None:
    for d in dirs:
        for name in ("classes.txt", "obj.names", "data.yaml", "dataset.yaml"):
            p = d / name
            if p.is_file():
                return p
    return None


# --------------------------------------------------------------------------- COCO
def load_coco(json_path: str | Path, images_dir: str | Path | None = None) -> Dataset:
    """Load a COCO detection JSON.

    ``images_dir`` is optional; when given, every image listed in the JSON is
    checked for existence and missing width/height are read from the file.
    """
    json_path = Path(json_path)
    images_dir = Path(images_dir) if images_dir else None
    coco = json.loads(json_path.read_text(encoding="utf-8"))
    classes = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}
    issues: list[dict] = []

    imgs: dict[int, dict] = {}
    for im in coco.get("images", []):
        w, h = im.get("width"), im.get("height")
        if images_dir is not None:
            p = images_dir / im["file_name"]
            if not p.is_file():
                issues.append(issue(im["file_name"], "missing_image", "error", "listed in JSON but file not found"))
            elif not w or not h:
                size = image_size(p)
                if size:
                    w, h = size
        imgs[int(im["id"])] = {"image_id": int(im["id"]), "file_name": im["file_name"], "width": w, "height": h}

    rows: list[dict] = []
    seen: set[int] = set()
    for ann in coco.get("annotations", []):
        img_id = int(ann.get("image_id", -1))
        meta = imgs.get(img_id)
        if meta is None:
            issues.append(issue(f"<image_id={img_id}>", "orphan_label", "error", f"annotation {ann.get('id')} refers to unknown image"))
            continue
        bbox = ann.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or not all(_is_number(v) for v in bbox):
            issues.append(issue(meta["file_name"], "malformed_line", "error", f"annotation {ann.get('id')}: bad bbox {bbox!r}"))
            continue
        cid = int(ann.get("category_id", -1))
        if cid not in classes:
            issues.append(issue(meta["file_name"], "unknown_class", "error", f"annotation {ann.get('id')}: category_id {cid} not in categories"))
        seen.add(img_id)
        x, y, w, h = (float(v) for v in bbox)
        rows.append({**meta, "class_id": cid, "class_name": classes.get(cid), "x_min": x, "y_min": y, "w": w, "h": h, "source": "coco"})

    for img_id, meta in imgs.items():
        if img_id not in seen:
            rows.append({**meta, "source": "coco"})

    df = make_frame(rows).sort_values(["file_name", "x_min"], na_position="last", kind="stable").reset_index(drop=True)
    return Dataset(df=df, classes=classes, fmt="coco", load_issues=issues, images_dir=images_dir)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# --------------------------------------------------------------------------- YOLO
def load_yolo(
    images_dir: str | Path,
    labels_dir: str | Path,
    classes: dict[int, str] | str | Path | None = None,
) -> Dataset:
    """Load a YOLO dataset: one ``<stem>.txt`` per image with ``cls cx cy w h`` (normalized).

    Labels are looked up at ``labels_dir / <image path relative to images_dir>.txt``,
    so nested split folders (images/train, labels/train) work. ``classes`` can be a
    mapping, a path to classes.txt / data.yaml, or None to auto-detect one next to
    the folders (falls back to ``class_<id>`` names).
    """
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    if classes is None:
        found = _find_classes_file(labels_dir, images_dir.parent, labels_dir.parent)
        classes = read_classes(found) if found else {}
    elif not isinstance(classes, dict):
        classes = read_classes(Path(classes))
    known_ids = set(classes)
    issues: list[dict] = []
    rows: list[dict] = []
    used_labels: set[Path] = set()

    for img_id, img_path in enumerate(list_images(images_dir), start=1):
        rel = img_path.relative_to(images_dir)
        name = rel.as_posix()
        size = image_size(img_path)
        if size is None:
            issues.append(issue(name, "unreadable_image", "error", "image could not be opened"))
            w_img = h_img = None
        else:
            w_img, h_img = size
        meta = {"image_id": img_id, "file_name": name, "width": w_img, "height": h_img, "source": "yolo"}
        lbl = (labels_dir / rel).with_suffix(".txt")
        used_labels.add(lbl.resolve())

        if not lbl.is_file():
            issues.append(issue(name, "missing_label", "error", f"no label file {lbl.name}"))
            rows.append(meta)
            continue
        lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8").splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            issues.append(issue(name, "empty_label", "warning", f"{lbl.name} is empty"))
            rows.append(meta)
            continue

        n_ok = 0
        for ln_no, ln in enumerate(lines, start=1):
            parts = ln.split()
            try:
                if len(parts) != 5:
                    raise ValueError(f"expected 5 values, got {len(parts)}")
                cid = int(float(parts[0]))
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
                    raise ValueError("non-finite value")
            except ValueError as exc:
                issues.append(issue(name, "malformed_line", "error", f"{lbl.name}:{ln_no}: {exc}: {ln!r}"))
                continue
            if known_ids and cid not in known_ids:
                issues.append(issue(name, "unknown_class", "error", f"{lbl.name}:{ln_no}: class id {cid} not in classes"))
            n_ok += 1
            if w_img and h_img:
                x, y, w, h = (cx - bw / 2) * w_img, (cy - bh / 2) * h_img, bw * w_img, bh * h_img
            else:
                x = y = w = h = float("nan")
            rows.append({**meta, "class_id": cid, "class_name": classes.get(cid), "x_min": x, "y_min": y, "w": w, "h": h})
        if n_ok == 0:
            rows.append(meta)

    if labels_dir.is_dir():
        for lbl in sorted(labels_dir.rglob("*.txt")):
            if lbl.name in {"classes.txt", "obj.names"} or lbl.resolve() in used_labels:
                continue
            issues.append(issue(lbl.relative_to(labels_dir).as_posix(), "orphan_label", "warning", "label file has no matching image"))

    df = make_frame(rows)
    return Dataset(df=df, classes=classes, fmt="yolo", load_issues=issues, images_dir=images_dir)


# --------------------------------------------------------------------------- auto
def detect_format(path: str | Path) -> str:
    """Guess 'coco' or 'yolo' for a JSON file or a dataset folder.

    A folder with a ``labels/`` subfolder is YOLO; otherwise a folder with a COCO
    JSON (``annotations.json`` or any ``*.json`` holding an ``images`` key) is COCO.
    """
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".json":
        return "coco"
    if (path / "labels").is_dir():
        return "yolo"
    if _find_coco_json(path):
        return "coco"
    raise ValueError(f"could not detect dataset format in {path} (expected labels/ or a COCO .json)")


def _find_coco_json(folder: Path) -> Path | None:
    preferred = [folder / "annotations.json", folder / "annotations" / "instances.json"]
    candidates = preferred + sorted(folder.glob("*.json")) + sorted((folder / "annotations").glob("*.json"))
    for p in candidates:
        if p.is_file():
            try:
                if "images" in json.loads(p.read_text(encoding="utf-8")):
                    return p
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
    return None


def load_dataset(path: str | Path, fmt: str = "auto", images_dir: str | Path | None = None) -> Dataset:
    """Load a dataset folder (or COCO JSON file) in either format.

    Expected layouts::

        <root>/images/...  <root>/labels/...  [<root>/classes.txt]   # yolo
        <root>/images/...  <root>/annotations.json                   # coco
    """
    path = Path(path)
    fmt = detect_format(path) if fmt == "auto" else fmt
    if fmt == "coco":
        json_path = path if path.is_file() else _find_coco_json(path)
        if json_path is None:
            raise FileNotFoundError(f"no COCO json found in {path}")
        root = json_path.parent if path.is_file() else path
        img_dir = Path(images_dir) if images_dir else (root / "images" if (root / "images").is_dir() else None)
        return load_coco(json_path, img_dir)
    if fmt == "yolo":
        img_dir = Path(images_dir) if images_dir else path / "images"
        return load_yolo(img_dir, path / "labels")
    raise ValueError(f"unknown format {fmt!r} (use coco, yolo or auto)")
