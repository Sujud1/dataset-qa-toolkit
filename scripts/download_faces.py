"""Download a few openly licensed (public-domain) photos with faces.

They go to ``data/sample/unlabeled/`` and have no labels on purpose: they are
the input for ``qa preannotate``. Each source and license is recorded in
``SOURCES.md``. A failed download is reported and skipped.

Usage::

    python scripts/download_faces.py --out data/sample/unlabeled
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

from PIL import Image

USER_AGENT = "dataset-qa-toolkit/0.1 (sample-data downloader)"
MAX_SIDE = 800

# (file name, url, credit / license)
SOURCES = [
    (
        "astronaut.jpg",
        "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/astronaut.png",
        "Eileen Collins, NASA. Public domain (via scikit-image sample data).",
    ),
    (
        "apollo11_crew.jpg",
        "https://commons.wikimedia.org/wiki/Special:FilePath/Apollo_11_Crew.jpg?width=800",
        "Apollo 11 crew portrait, NASA. Public domain (Wikimedia Commons).",
    ),
    (
        "einstein.jpg",
        "https://commons.wikimedia.org/wiki/Special:FilePath/Albert_Einstein_Head.jpg?width=800",
        "Albert Einstein, photo by Oren Jack Turner, 1947. Public domain (Wikimedia Commons).",
    ),
    (
        "lincoln.jpg",
        "https://commons.wikimedia.org/wiki/Special:FilePath/Abraham_Lincoln_O-77_matte_collodion_print.jpg?width=800",
        "Abraham Lincoln, photo by Alexander Gardner, 1863. Public domain (Wikimedia Commons).",
    ),
]


def fetch(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/sample/unlabeled"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    lines = ["# Unlabeled sample images", "", "Downloaded by `scripts/download_faces.py`.", ""]
    ok = 0
    for name, url, credit in SOURCES:
        try:
            img = Image.open(io.BytesIO(fetch(url))).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            img.save(args.out / name, quality=88)
            lines.append(f"- `{name}`: {credit} Source: <{url}>")
            ok += 1
            print(f"ok    {name} {img.size}")
        except Exception as exc:  # network errors, bad image, ...
            print(f"skip  {name}: {exc}")
    (args.out / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{ok}/{len(SOURCES)} images saved to {args.out}")


if __name__ == "__main__":
    main()
