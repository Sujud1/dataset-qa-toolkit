"""Stratified train/val split at the image level.

Each image is assigned to one stratum: the **rarest** class it contains
(so rare classes are spread over both splits first), or ``__empty__`` for
images without boxes. Every stratum is shuffled with a fixed seed and split
by the requested ratio, which keeps per-class proportions close in train and
val even for multi-label images.
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from .convert import all_class_ids, write_coco, write_yolo
from .schema import Dataset

EMPTY = "__empty__"


def image_strata(ds: Dataset) -> pd.Series:
    """file_name -> stratum label (rarest class name in the image, or __empty__)."""
    ann = ds.annotations
    freq = ann.groupby("class_id").size()
    strata = {}
    for fname, g in ann.groupby("file_name"):
        rarest = min(g.class_id.unique(), key=lambda c: (freq[c], c))
        strata[fname] = str(int(rarest))
    s = pd.Series(strata, dtype="object")
    return s.reindex(ds.images.file_name).fillna(EMPTY)


def stratified_split(ds: Dataset, val: float = 0.2, seed: int = 0) -> pd.Series:
    """Return a Series file_name -> 'train' | 'val'."""
    if not 0.0 <= val < 1.0:
        raise ValueError("val must be in [0, 1)")
    rng = random.Random(seed)
    strata = image_strata(ds)
    out: dict[str, str] = {}
    carry = 0.0  # carry rounding error across strata so the total stays close to val
    for label in sorted(strata.unique()):
        files = sorted(strata[strata == label].index)
        rng.shuffle(files)
        exact = len(files) * val + carry
        n_val = int(round(exact))
        if len(files) >= 2 and val > 0:
            n_val = min(max(n_val, 1), len(files) - 1)  # every stratum with >=2 images in both splits
        n_val = min(n_val, len(files))
        carry = exact - n_val
        for i, f in enumerate(files):
            out[f] = "val" if i < n_val else "train"
    return pd.Series(out, name="split").reindex(ds.images.file_name)


def subset(ds: Dataset, files) -> Dataset:
    files = set(files)
    return Dataset(
        df=ds.df[ds.df.file_name.isin(files)].reset_index(drop=True),
        classes=ds.classes,
        fmt=ds.fmt,
        load_issues=[i for i in ds.load_issues if i["file_name"] in files],
        images_dir=ds.images_dir,
    )


def split_summary(ds: Dataset, assignment: pd.Series) -> pd.DataFrame:
    """Box counts and shares per class for each split (plus image counts)."""
    a = ds.annotations.assign(split=ds.annotations.file_name.map(assignment))
    a["class_name"] = a.class_name.fillna("class_" + a.class_id.astype(int).astype(str))
    t = pd.crosstab(a.class_name, a.split).reindex(columns=["train", "val"], fill_value=0)
    for col in ("train", "val"):
        tot = t[col].sum()
        t[f"{col}_share"] = (t[col] / tot).round(3) if tot else 0.0
    return t.reset_index()


def write_split(
    ds: Dataset,
    assignment: pd.Series,
    out_dir: str | Path,
    *,
    fmt: str | None = None,
    copy_images: bool = True,
) -> dict[str, Path]:
    """Write ``train.txt`` / ``val.txt`` (image paths) and one dataset folder per split.

    ``fmt`` defaults to the source format. Layout::

        out_dir/train.txt  out_dir/val.txt
        out_dir/train/{images,labels,classes.txt | annotations.json}
        out_dir/val/...
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = fmt or ds.fmt
    paths: dict[str, Path] = {}
    class_ids = all_class_ids(ds)
    for part in ("train", "val"):
        files = sorted(assignment[assignment == part].index)
        if copy_images or ds.images_dir is None:
            listed = [f"{part}/images/{f}" for f in files]
        else:
            listed = [(Path(ds.images_dir) / f).resolve().as_posix() for f in files]
        (out_dir / f"{part}.txt").write_text("".join(f"{p}\n" for p in listed), encoding="utf-8")
        sub = subset(ds, files)
        target = out_dir / part
        if fmt == "yolo":
            write_yolo(sub, target, clip=False, copy_images=copy_images, class_ids=class_ids)
        else:
            write_coco(sub, target, clip=False, copy_images=copy_images)
        paths[part] = target
    summary = split_summary(ds, assignment)
    summary.to_csv(out_dir / "split_summary.csv", index=False)
    return paths
