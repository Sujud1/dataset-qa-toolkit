"""Generate a small, deterministic synthetic bbox dataset with planted QA issues.

Output (default ``data/sample``)::

    images/*.jpg          synthetic 640x480 images
    labels/*.txt          YOLO labels (class cx cy w h, normalized)
    classes.txt           class names, one per line
    annotations.json      the same labels in COCO format
    PLANTED_ISSUES.md     list of the errors planted on purpose

Classes are deliberately imbalanced (face >> mask >> hand) so the report's
imbalance warning fires.

Usage::

    python scripts/make_synthetic.py --out data/sample --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

CLASSES = ["face", "mask", "hand"]
CLASS_WEIGHTS = [0.80, 0.17, 0.03]
COLORS = {"face": (230, 180, 140), "mask": (70, 130, 200), "hand": (200, 120, 90)}
W, H = 640, 480
N_IMAGES = 40


def _draw_object(draw: ImageDraw.ImageDraw, cls: str, box: tuple[float, float, float, float]) -> None:
    x, y, w, h = box
    shape = [x, y, x + w, y + h]
    if cls == "face":
        draw.ellipse(shape, fill=COLORS[cls], outline=(60, 40, 30), width=2)
        # eyes + mouth so it at least looks like a face
        ex = w * 0.22
        ey = h * 0.35
        r = max(w, h) * 0.05
        for cx in (x + w / 2 - ex, x + w / 2 + ex):
            draw.ellipse([cx - r, y + ey - r, cx + r, y + ey + r], fill=(30, 30, 30))
        draw.arc([x + w * 0.3, y + h * 0.5, x + w * 0.7, y + h * 0.8], 20, 160, fill=(120, 30, 30), width=2)
    elif cls == "mask":
        draw.rounded_rectangle(shape, radius=min(w, h) * 0.3, fill=COLORS[cls])
    else:
        draw.rectangle(shape, fill=COLORS[cls], outline=(90, 50, 30), width=2)


def _random_box(rng: random.Random, cls: str) -> tuple[float, float, float, float]:
    if cls == "face":
        w = rng.uniform(40, 200)
        h = w * rng.uniform(1.0, 1.35)
    elif cls == "mask":
        w = rng.uniform(30, 120)
        h = w * rng.uniform(0.5, 0.8)
    else:
        w = rng.uniform(20, 70)
        h = w * rng.uniform(1.2, 2.0)
    x = rng.uniform(0, W - w)
    y = rng.uniform(0, H - h)
    return (round(x, 1), round(y, 1), round(w, 1), round(h, 1))


def _to_yolo(cls_id: int, box: tuple[float, float, float, float]) -> str:
    x, y, w, h = box
    return f"{cls_id} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"


def generate(out: Path, seed: int = 0) -> dict:
    rng = random.Random(seed)
    img_dir = out / "images"
    lbl_dir = out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict] = []
    annotations: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = {}

    for i in range(N_IMAGES):
        name = f"img_{i:03d}.jpg"
        bg = tuple(rng.randint(150, 235) for _ in range(3))
        img = Image.new("RGB", (W, H), bg)
        draw = ImageDraw.Draw(img)
        objs = []
        n = rng.choice([1, 1, 2, 2, 3, 4])
        for _ in range(n):
            cls = rng.choices(CLASSES, CLASS_WEIGHTS)[0]
            box = _random_box(rng, cls)
            _draw_object(draw, cls, box)
            objs.append((CLASSES.index(cls), box))
        img.save(img_dir / name, quality=85)
        images.append({"file_name": name, "width": W, "height": H})
        annotations[name] = objs

    planted: list[str] = []

    # 1. box partly outside the image
    annotations["img_001.jpg"].append((0, (560.0, 400.0, 150.0, 120.0)))
    planted.append("img_001.jpg: face box extends outside the image (out_of_bounds)")
    # 2. box with negative origin
    annotations["img_002.jpg"].append((1, (-25.0, 10.0, 80.0, 50.0)))
    planted.append("img_002.jpg: mask box with negative x (out_of_bounds)")
    # 3. zero-size boxes
    annotations["img_003.jpg"].append((0, (100.0, 100.0, 0.0, 40.0)))
    annotations["img_004.jpg"].append((2, (200.0, 150.0, 30.0, 0.0)))
    planted.append("img_003.jpg / img_004.jpg: zero-width / zero-height box (zero_size)")
    # 4. exact duplicate and near duplicate
    annotations["img_005.jpg"].append(annotations["img_005.jpg"][0])
    cid, (x, y, w, h) = annotations["img_006.jpg"][0]
    annotations["img_006.jpg"].append((cid, (x + 1.0, y + 0.5, w, h)))
    planted.append("img_005.jpg: exact duplicate box; img_006.jpg: near-duplicate box (duplicate)")
    # 5. image annotated with nothing (empty label file / no COCO anns)
    annotations["img_007.jpg"] = []
    planted.append("img_007.jpg: empty YOLO label file, no COCO annotations (empty_label / unannotated_image)")

    # ---- YOLO ----
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    for name, objs in annotations.items():
        if name == "img_008.jpg":
            continue  # 6. missing label file
        lines = [_to_yolo(c, b) for c, b in objs]
        if name == "img_009.jpg":
            lines.append("0 0.5 0.5 0.1")  # 7. malformed (4 values)
            lines.append("7 0.5 0.5 0.1 0.1")  # 8. unknown class id
        (lbl_dir / name.replace(".jpg", ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
    planted.append("img_008.jpg: YOLO label file missing (missing_label)")
    planted.append("img_009.jpg: malformed YOLO line + unknown class id 7 (malformed_line / unknown_class)")
    # 9. orphan label with no image
    (lbl_dir / "img_999.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    planted.append("labels/img_999.txt: label file without an image (orphan_label)")

    # ---- COCO ----
    coco = {
        "info": {"description": "dataset-qa-toolkit synthetic sample", "version": "1.0"},
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": c} for i, c in enumerate(CLASSES)],
    }
    ann_id = 1
    for img_id, meta in enumerate(images, start=1):
        coco["images"].append({"id": img_id, **meta})
        for cid, box in annotations[meta["file_name"]]:
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": list(box),
                    "area": round(box[2] * box[3], 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    (out / "annotations.json").write_text(json.dumps(coco, indent=1), encoding="utf-8")

    (out / "PLANTED_ISSUES.md").write_text(
        "# Planted issues\n\nThese errors are inserted on purpose by `scripts/make_synthetic.py` "
        "so that `qa check` has something to find.\n\n" + "\n".join(f"- {p}" for p in planted) + "\n",
        encoding="utf-8",
    )
    return coco


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/sample"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    coco = generate(args.out, args.seed)
    print(f"Wrote {len(coco['images'])} images, {len(coco['annotations'])} annotations to {args.out}")


if __name__ == "__main__":
    main()
