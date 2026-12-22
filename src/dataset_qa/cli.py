"""Command-line interface: ``qa check | report | convert | split | preannotate``.

Run ``qa <command> -h`` for the options of each command.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__

EXIT_OK, EXIT_ISSUES, EXIT_USAGE = 0, 1, 2


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("data", type=Path, help="dataset folder (images/ + labels/ or a COCO json) or a COCO .json file")
    p.add_argument("--format", "-f", choices=["auto", "coco", "yolo"], default="auto", help="input format (default: auto)")
    p.add_argument("--images", type=Path, help="images folder, if not <data>/images")


def _load(args):
    from .loaders import load_dataset

    return load_dataset(args.data, fmt=args.format, images_dir=args.images)


def _print_table(rows: list[tuple], headers: tuple) -> None:
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = "  ".join(f"{{:<{w}}}" for w in widths)
    print(line.format(*headers))
    print(line.format(*("-" * w for w in widths)))
    for r in rows:
        print(line.format(*r))


# --------------------------------------------------------------------------- commands
def cmd_check(args) -> int:
    from .checks import run_all_checks, summarize, write_issues_csv

    ds = _load(args)
    issues = run_all_checks(ds, bounds_tol=args.bounds_tol, min_box_size=args.min_box_size, dup_iou=args.dup_iou)
    out = write_issues_csv(issues, args.out)
    n_err = int((issues.severity == "error").sum()) if len(issues) else 0
    n_warn = len(issues) - n_err
    print(f"{ds.fmt.upper()} dataset: {len(ds.images)} images, {len(ds.annotations)} boxes, {len(ds.classes)} classes")
    if issues.empty:
        print("No issues found.")
    else:
        s = summarize(issues)
        _print_table([(r.check, r.severity, r.count, r.description) for r in s.itertuples()], ("check", "severity", "count", "description"))
    print(f"\n{n_err} errors, {n_warn} warnings -> {out}")
    if args.fail_on == "error" and n_err:
        return EXIT_ISSUES
    if args.fail_on == "warning" and len(issues):
        return EXIT_ISSUES
    return EXIT_OK


def cmd_report(args) -> int:
    from .checks import run_all_checks
    from .metrics import compute_metrics
    from .report import build_report

    ds = _load(args)
    m = compute_metrics(ds, imbalance_threshold=args.imbalance_threshold, min_samples=args.min_samples)
    issues = run_all_checks(ds)
    out = build_report(
        ds,
        args.out,
        issues=issues,
        metrics=m,
        title=args.title,
        min_samples=args.min_samples,
        save_charts_dir=args.charts_dir,
    )
    print(f"{m.n_images} images, {m.n_annotations} boxes, {m.n_classes} classes, {len(issues)} issues")
    for w in m.warnings:
        print(f"  [gap] {w}")
    print(f"Report written to {out}")
    return EXIT_OK


def cmd_convert(args) -> int:
    from .convert import convert

    ds = _load(args)
    clip = (args.to == "yolo") if args.clip is None else args.clip
    r = convert(ds, args.to, args.out, clip=clip, copy_images=not args.no_images)
    print(f"{ds.fmt} -> {args.to}: {r.n_images} images, {r.n_boxes} boxes written to {r.out}")
    if r.clipped:
        print(f"  {r.clipped} boxes clipped to the image")
    if r.skipped:
        print(f"  {r.skipped} invalid boxes skipped (zero size or no area left after clipping)")
    if any(k != v for k, v in r.class_map.items()):
        print("  class ids remapped: " + ", ".join(f"{k}->{v}" for k, v in r.class_map.items()))
    return EXIT_OK


def cmd_split(args) -> int:
    from .split import split_summary, stratified_split, write_split

    ds = _load(args)
    a = stratified_split(ds, val=args.val, seed=args.seed)
    write_split(ds, a, args.out, fmt=args.out_format, copy_images=not args.no_images)
    n_val = int((a == "val").sum())
    print(f"{len(a) - n_val} train / {n_val} val images (seed {args.seed}) -> {args.out}")
    s = split_summary(ds, a)
    _print_table(
        [(r.class_name, r.train, r.val, f"{r.train_share:.1%}", f"{r.val_share:.1%}") for r in s.itertuples()],
        ("class", "train", "val", "train %", "val %"),
    )
    return EXIT_OK


def cmd_preannotate(args) -> int:
    from .preannotate import preannotate

    coco = preannotate(
        args.images_dir,
        args.out,
        detector=args.detector,
        model_path=args.model,
        score_thr=args.score_thr,
        min_size=args.min_size,
        category=args.category,
        preview_dir=args.preview_dir,
    )
    n_img = len(coco["images"])
    with_faces = len({a["image_id"] for a in coco["annotations"]})
    print(f"{len(coco['annotations'])} draft boxes in {with_faces}/{n_img} images -> {args.out}")
    if args.preview_dir:
        print(f"previews in {args.preview_dir}")
    return EXIT_OK


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qa", description="Quality checks and automation for bounding-box image datasets (COCO / YOLO).")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("check", help="validate annotations and write a CSV of issues")
    _add_data_args(p)
    p.add_argument("--out", "-o", type=Path, default=Path("out/issues.csv"), help="CSV path (default: out/issues.csv)")
    p.add_argument("--bounds-tol", type=float, default=1.0, help="pixels a box may leave the image (default 1)")
    p.add_argument("--min-box-size", type=float, default=4.0, help="flag boxes smaller than this, px (default 4)")
    p.add_argument("--dup-iou", type=float, default=0.95, help="IoU for duplicate boxes (default 0.95)")
    p.add_argument("--fail-on", choices=["error", "warning", "never"], default="error", help="exit 1 when issues of this level exist (default: error)")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("report", help="write an HTML report with charts and data gaps")
    _add_data_args(p)
    p.add_argument("--out", "-o", type=Path, default=Path("out/report.html"))
    p.add_argument("--title", default=None)
    p.add_argument("--min-samples", type=int, default=10, help="warn when a class has fewer boxes (default 10)")
    p.add_argument("--imbalance-threshold", type=float, default=10.0, help="warn when max/min class ratio exceeds this (default 10)")
    p.add_argument("--charts-dir", type=Path, default=None, help="also save the chart PNGs here")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("convert", help="convert between COCO and YOLO")
    _add_data_args(p)
    p.add_argument("--to", required=True, choices=["coco", "yolo"])
    p.add_argument("--out", "-o", type=Path, required=True, help="output folder")
    p.add_argument("--no-images", action="store_true", help="write labels only, do not copy images")
    clip = p.add_mutually_exclusive_group()
    clip.add_argument("--clip", dest="clip", action="store_true", default=None, help="clip boxes to the image (default for YOLO)")
    clip.add_argument("--no-clip", dest="clip", action="store_false", help="keep boxes as they are (default for COCO)")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("split", help="stratified train/val split")
    _add_data_args(p)
    p.add_argument("--out", "-o", type=Path, required=True, help="output folder")
    p.add_argument("--val", type=float, default=0.2, help="validation fraction (default 0.2)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-format", choices=["coco", "yolo"], default=None, help="format of the split folders (default: same as input)")
    p.add_argument("--no-images", action="store_true", help="do not copy images; train.txt/val.txt list absolute paths")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("preannotate", help="detect faces in unlabeled images and save draft COCO boxes")
    p.add_argument("images_dir", type=Path)
    p.add_argument("--out", "-o", type=Path, default=Path("out/drafts.json"))
    p.add_argument("--detector", choices=["yunet", "haar"], default="yunet", help="yunet (default, DNN) or haar (OpenCV 4 only)")
    p.add_argument("--model", type=Path, default=None, help="local YuNet .onnx (otherwise downloaded once and cached)")
    p.add_argument("--score-thr", type=float, default=0.6)
    p.add_argument("--min-size", type=float, default=8.0, help="drop boxes smaller than this, px")
    p.add_argument("--category", default="face")
    p.add_argument("--preview-dir", type=Path, default=None, help="save images with the draft boxes drawn")
    p.set_defaults(func=cmd_preannotate)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"qa {args.command}: error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
