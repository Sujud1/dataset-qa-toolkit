# dataset-qa-toolkit

[![tests](https://github.com/Sujud1/dataset-qa-toolkit/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Sujud1/dataset-qa-toolkit/actions/workflows/tests.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Sujud1/dataset-qa-toolkit/badges/coverage.json)](https://github.com/Sujud1/dataset-qa-toolkit/actions/workflows/tests.yml)

A command-line tool for quality checks on object-detection datasets: images with bounding boxes in **COCO JSON** or **YOLO txt** format.

Before you train a detector, it answers these questions:

- **Are the labels broken?** Boxes outside the image, zero-size boxes, duplicates, missing or empty label files, unknown class ids, lines that cannot be parsed.
- **Where are the gaps?** Class imbalance, classes with too few examples, object sizes the model never sees, empty regions of the frame, images with no annotations.
- **Can I fix the plumbing quickly?** It converts COCO ↔ YOLO and makes a stratified train/val split.
- **Can I label faster?** It runs a pretrained face detector on unlabeled images and saves draft boxes in COCO format for a human to review.

```
qa check        validate annotations -> issues.csv (exit code 1 on errors, for CI)
qa report       self-contained HTML report with charts and a list of data gaps
qa convert      COCO <-> YOLO
qa split        stratified train/val split
qa preannotate  face detector -> draft COCO boxes
```

---

## The report

`qa report` writes a single HTML file. The charts are embedded as images, so you can attach the file to a ticket or e-mail it.

**Summary and gaps.** The issue counts by severity come first, then every coverage gap the tool found:

![Report summary](docs/screenshots/report_summary.png)

**Charts:**
- class distribution against a minimum-sample line
- issues by check
- box size against the COCO small/medium/large thresholds
- size coverage per class
- aspect ratio
- objects per image
- where box centres fall in the frame

![Report charts](docs/screenshots/report_charts.png)

**Images with errors.** These are drawn with their boxes. Boxes outside the image or with zero area are drawn in red:

![Flagged images](docs/screenshots/report_previews.png)

The report ends with a class table and the full list of issues.

## Pre-annotation

`qa preannotate` runs OpenCV's YuNet face detector over a folder of unlabeled images. It writes the boxes as COCO annotations with `"draft": true` and a `score`, ready to import into CVAT or Label Studio for review:

![Draft face boxes](docs/screenshots/preannotate_apollo11.jpg)

*Apollo 11 crew portrait, NASA (public domain).*

---

## Quick start

Requires Python 3.10+. CI tests 3.11, 3.12 and 3.13 on Ubuntu and Windows. It installs the headless OpenCV build (`opencv-python-headless`), because the tool never opens a window.

```bash
git clone https://github.com/Sujud1/dataset-qa-toolkit.git
cd dataset-qa-toolkit
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

Run it on the bundled sample dataset:

```bash
qa check data/sample                          # issues table + out/issues.csv
qa report data/sample -o out/report.html      # open out/report.html in a browser
qa convert data/sample -f coco --to yolo -o out/yolo
qa split data/sample --val 0.2 --seed 0 -o out/split
qa preannotate data/sample/unlabeled -o out/drafts.json --preview-dir out/previews
```

`python -m dataset_qa ...` works too. Every command has `-h`.

### Example: `qa check data/sample`

```
YOLO dataset: 40 images, 85 boxes, 3 classes
check           severity  count  description
--------------  --------  -----  -----------------------------------------------
zero_size       error     2      Box with zero or negative width/height
out_of_bounds   error     2      Box extends outside the image
duplicate       error     1      Same-class boxes that overlap almost completely
duplicate       warning   1      Same-class boxes that overlap almost completely
empty_label     warning   1      Label file exists but is empty
missing_label   error     1      Image has no label file (YOLO)
malformed_line  error     1      Annotation that cannot be parsed
orphan_label    warning   1      Label without a matching image
unknown_class   error     1      Class id not in the class list

8 errors, 3 warnings -> out/issues.csv
```

The CSV has one row per issue, with the columns `file_name, check, severity, detail`.

### Example: `qa split data/sample -f coco -o out/split`

```
32 train / 8 val images (seed 0) -> out/split
class  train  val  train %  val %
-----  -----  ---  -------  -----
face   54     9    73.0%    64.3%
hand   3      1    4.1%     7.1%
mask   17     4    23.0%    28.6%
```

---

## Input formats

The format is detected automatically. Force it with `-f coco` or `-f yolo`.

| Format | Layout |
|---|---|
| YOLO | `<root>/images/**/*.jpg`, `<root>/labels/**/*.txt` (`class cx cy w h`, normalized), class names in `classes.txt`, `obj.names` or `data.yaml` |
| COCO | `<root>/images/...` and `<root>/annotations.json` (or pass the `.json` file directly) |

Nested split folders such as `images/train` with `labels/train` are supported. If a folder has both `labels/` and a COCO JSON, `auto` picks YOLO.

Internally, both formats load into one pandas DataFrame with one row per box: `image_id, file_name, width, height, class_id, class_name, x_min, y_min, w, h, source`. Coordinates are absolute pixels. Images without boxes are kept as rows with empty box fields, so they are never silently dropped.

## Checks

| Check | Severity | What it finds |
|---|---|---|
| `missing_label` | error | Image has no YOLO label file |
| `empty_label` | warning | Label file exists but is empty |
| `orphan_label` | warning | Label file with no matching image, or a COCO annotation pointing at an unknown image |
| `malformed_line` | error | YOLO line without 5 numbers, or a COCO bbox that is not 4 numbers |
| `unknown_class` | error | Class id not in `classes.txt` or the COCO categories |
| `missing_image` | error | Image listed in COCO JSON but not on disk |
| `unreadable_image` | error | Image file cannot be opened |
| `out_of_bounds` | error | Box leaves the image by more than `--bounds-tol` px (default 1) |
| `zero_size` | error | Width or height ≤ 0 |
| `tiny_box` | warning | Box smaller than `--min-box-size` px (default 4) |
| `duplicate` | error / warning | Same image and class: exact copy (error), or IoU ≥ `--dup-iou` (default 0.95, warning) |
| `unannotated_image` | warning | Image with no boxes (a background image, or a forgotten one?) |

`qa check` exits with code 1 when it finds errors, so you can use it as a CI gate. Change this with `--fail-on warning` or `--fail-on never`.

## Metrics and gap warnings

`qa report` (and `dataset_qa.metrics.compute_metrics`) computes:

- box count, share and image count per class
- box area, relative area, aspect ratio and centre position
- objects per image
- COCO size buckets (small < 32², medium < 96², large)

It warns when:
- the largest/smallest class ratio is above `--imbalance-threshold` (default 10×, computed over declared classes)
- a class has fewer than `--min-samples` boxes (default 10), or none at all
- a size bucket is empty or under 5% of boxes
- more than 20% of images have no annotations

## Automation

**`qa convert`** writes any loaded dataset in the other format:
- **COCO → YOLO:** COCO category ids (often 1-based or sparse) are remapped to `0..n-1`, and any remapping is printed.
- **Clipping:** boxes are clipped to the image by default for YOLO (`--no-clip` turns this off) and left as they are for COCO (`--clip` turns it on). Zero-area boxes are skipped and counted.
- **Images:** they are copied unless you pass `--no-images`.

**`qa split`** assigns each image to a *stratum*, which is the **rarest** class it contains, so rare classes reach both splits first. Images without boxes get their own stratum. Each stratum is shuffled with `--seed` and split by `--val`. A stratum with at least 2 images always puts at least one image in each split. Output:
- `train/` and `val/` dataset folders (same format as the input, or `--out-format`)
- `train.txt` and `val.txt`
- `split_summary.csv` with per-class shares

## Pre-annotation details

| Detector | Notes |
|---|---|
| `yunet` (default) | OpenCV DNN face detector (`cv2.FaceDetectorYN`). The ~230 KB ONNX model is downloaded once from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) to `~/.cache/dataset-qa-toolkit` (override with `DATASET_QA_CACHE`) and verified by SHA-256. Use `--model path.onnx` to work offline. |
| `haar` | The classic Haar cascade. It is only available with **OpenCV 4.x**, because OpenCV 5 removed `CascadeClassifier`. It gives no confidence scores. |

Useful options:
- `--score-thr` (default 0.6) and `--min-size` (default 8 px) filter the detections.
- `--category` renames the class.
- `--preview-dir` saves images with the boxes drawn on them.

## Sample data

`data/sample` is generated by `scripts/make_synthetic.py`, which is deterministic (`--seed 0`). It contains:
- 40 synthetic images of 640×480 with three deliberately imbalanced classes (`face`, `mask`, `hand`)
- the same labels in both YOLO and COCO format
- planted errors for every check, listed in [`data/sample/PLANTED_ISSUES.md`](data/sample/PLANTED_ISSUES.md)

`data/sample/unlabeled` holds four public-domain photos with faces, used for the pre-annotation demo. `scripts/download_faces.py` downloads them; sources and licenses are in [`SOURCES.md`](data/sample/unlabeled/SOURCES.md).

To regenerate them:

```bash
python scripts/make_synthetic.py --out data/sample --seed 0
python scripts/download_faces.py --out data/sample/unlabeled
```

## Tests

```bash
pytest                       # 67 tests
pytest --cov=dataset_qa      # with coverage (~94%)
```

Every module has its own test file. The tests build tiny datasets in temporary folders and use a fake face detector, so they run offline. Two extra tests run the real YuNet model on the sample photos, and they are skipped unless the model is already cached.

CI ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs the suite with coverage on every push and pull request to `main`. It also runs `qa check data/sample -f coco` as a smoke test, which must exit with code 1 because of the planted errors. On `main`, the coverage figure is published to the `badges` branch for the badge above.

## Project layout

```
src/dataset_qa/
  schema.py        canonical DataFrame + Dataset container
  loaders.py       COCO / YOLO loaders, format auto-detection
  checks.py        validation checks -> issues table / CSV
  metrics.py       statistics and gap warnings
  report.py        Matplotlib charts + Jinja2 HTML report (templates/report.html)
  convert.py       COCO <-> YOLO
  split.py         stratified train/val split
  preannotate.py   face detection -> draft COCO
  cli.py           argparse entry point (`qa`)
scripts/           sample-data generator and downloader
data/sample/       bundled sample dataset
tests/             pytest suite
```

## License

MIT
