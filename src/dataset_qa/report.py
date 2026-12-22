"""Self-contained HTML report with Matplotlib charts.

All charts are rendered to PNG and embedded as base64, so ``report.html`` is a
single file you can e-mail or attach to a ticket. ``save_charts_dir`` also
writes the PNGs to disk (used for the README screenshots).
"""

from __future__ import annotations

import base64
import datetime as dt
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from jinja2 import Environment, PackageLoader, select_autoescape  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from . import __version__  # noqa: E402
from .checks import CHECK_DESCRIPTIONS, run_all_checks, summarize  # noqa: E402
from .metrics import MEDIUM_MAX, SMALL_MAX, Metrics, compute_metrics  # noqa: E402
from .schema import Dataset  # noqa: E402

# ---- palette (light mode; static images) ---------------------------------
SERIES = "#257de0"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
STATUS = {"error": "#dc3c3d", "warning": "#fbb315"}
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 18,
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _ref_line(ax, x: float, label: str) -> None:
    """Dashed reference line in the secondary ink, labelled with name + value."""
    ax.axvline(x, color=INK_2, lw=1.5, ls=(0, (6, 4)), zorder=3)
    ax.annotate(label, (x, 1), xycoords=("data", "axes fraction"), xytext=(0, 3),
                textcoords="offset points", va="bottom", ha="center", fontsize=9, color=INK_2,
                annotation_clip=False)


def _int_axis(axis) -> None:
    axis.set_major_locator(MaxNLocator(integer=True))


def _empty(ax, msg: str = "No data") -> None:
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=INK_2, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


# ---- charts -----------------------------------------------------------------
def chart_class_distribution(m: Metrics, min_samples: int = 10):
    cc = m.class_counts.sort_values("count")
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(cc) + 1.4))
    if cc.empty:
        _empty(ax)
    else:
        bars = ax.barh(cc.class_name, cc["count"], height=0.55, color=SERIES, zorder=2)
        ax.grid(axis="y", visible=False)
        xmax = max(cc["count"].max(), min_samples) * 1.25
        ax.set_xlim(0, xmax)
        for b, r in zip(bars, cc.itertuples()):
            low = r.count < min_samples
            note = "  · below minimum" if low else ""
            x = max(b.get_width(), min_samples) if low else b.get_width()
            ax.annotate(f"{r.count} ({r.share:.0%}){note}", (x, b.get_y() + b.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        _ref_line(ax, min_samples, f"min {min_samples}")
        _int_axis(ax.xaxis)
        ax.set_xlabel("boxes")
    ax.set_title("Class distribution")
    return fig


def chart_box_size(m: Metrics):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    side = np.sqrt(m.boxes.area.to_numpy()) if len(m.boxes) else np.array([])
    if side.size == 0:
        _empty(ax)
    else:
        hi = max(side.max(), 110)
        ax.hist(side, bins=np.linspace(0, hi, 30), color=SERIES, edgecolor="white", linewidth=2, zorder=2)
        _ref_line(ax, np.sqrt(SMALL_MAX), "small | 32px")
        _ref_line(ax, np.sqrt(MEDIUM_MAX), "medium | 96px")
        _int_axis(ax.yaxis)
        ax.set_xlabel("box size, √area (px)")
        ax.set_ylabel("boxes")
        ax.grid(axis="x", visible=False)
    ax.set_title("Box size (COCO small / medium / large)")
    return fig


def chart_aspect_ratio(m: Metrics):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ar = m.boxes.aspect.to_numpy() if len(m.boxes) else np.array([])
    if ar.size == 0:
        _empty(ax)
    else:
        lo, hi = min(ar.min(), 0.25), max(ar.max(), 4)
        ax.hist(ar, bins=np.geomspace(lo, hi, 30), color=SERIES, edgecolor="white", linewidth=2, zorder=2)
        ax.set_xscale("log")
        ticks = [t for t in (0.25, 0.5, 1, 2, 4) if lo <= t <= hi]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        _ref_line(ax, 1.0, "square")
        _int_axis(ax.yaxis)
        ax.set_xlabel("aspect ratio w / h (log scale)")
        ax.set_ylabel("boxes")
        ax.grid(axis="x", visible=False)
    ax.set_title("Box aspect ratio")
    return fig


def chart_objects_per_image(m: Metrics):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    if len(m.per_image) == 0:
        _empty(ax)
    else:
        vc = m.per_image.value_counts().sort_index()
        xs = np.arange(0, vc.index.max() + 1)
        ys = vc.reindex(xs, fill_value=0)
        ax.bar(xs, ys, width=0.6, color=SERIES, zorder=2)
        if ys.iloc[0] > 0:
            ax.annotate(f"{ys.iloc[0]} empty", (0, ys.iloc[0]), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.set_xticks(xs)
        _int_axis(ax.yaxis)
        ax.set_xlabel("objects in image")
        ax.set_ylabel("images")
        ax.grid(axis="x", visible=False)
    ax.set_title("Objects per image")
    return fig


def chart_box_centers(m: Metrics, bins: int = 12):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    b = m.boxes.dropna(subset=["cx_rel", "cy_rel"]) if len(m.boxes) else m.boxes
    if len(b) == 0:
        _empty(ax)
    else:
        h, _, _ = np.histogram2d(b.cy_rel.clip(0, 1), b.cx_rel.clip(0, 1), bins=bins, range=[[0, 1], [0, 1]])
        im = ax.imshow(h, cmap=SEQ_CMAP, extent=(0, 1, 1, 0), aspect="auto", interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _int_axis(cb.ax.yaxis)
        cb.set_label("boxes", color=INK_2)
        cb.outline.set_edgecolor(AXIS)
        empty_share = (h == 0).mean()
        ax.set_xlabel(f"x (relative)  ·  {empty_share:.0%} of cells have no boxes")
        ax.set_ylabel("y (relative)")
        ax.grid(False)
    ax.set_title("Where boxes are (centre heatmap)")
    return fig


def chart_size_buckets_by_class(m: Metrics):
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * max(m.n_classes, 1) + 1.6))
    if len(m.boxes) == 0:
        _empty(ax)
    else:
        t = pd.crosstab(m.boxes.class_name, m.boxes.size_bucket).reindex(columns=["small", "medium", "large"], fill_value=0)
        t = t.reindex(m.class_counts.class_name[::-1]).fillna(0)
        shades = {"small": "#9dc8f7", "medium": "#338ced", "large": "#0f4a96"}
        left = np.zeros(len(t))
        for col in t.columns:
            ax.barh(t.index, t[col], left=left, height=0.55, color=shades[col], edgecolor="white", linewidth=2, label=col, zorder=2)
            left += t[col].to_numpy()
        for i, (name, row) in enumerate(t.iterrows()):
            missing = [c for c in t.columns if row[c] == 0]
            if missing and row.sum() > 0:
                ax.annotate("no " + "/".join(missing), (row.sum(), i), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=9, color=INK_2)
        ax.set_xlim(0, left.max() * 1.35 if left.max() else 1)
        _int_axis(ax.xaxis)
        ax.legend(frameon=False, ncols=3, loc="lower right", bbox_to_anchor=(1, 1), fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("boxes")
    ax.set_title("Size coverage per class")
    return fig


def chart_issues(issues: pd.DataFrame):
    s = summarize(issues)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * max(len(s), 1) + 1.4))
    if s.empty:
        _empty(ax, "No issues found")
    else:
        s = s.sort_values("count")
        labels = [f"{r.check} ({r.severity})" for r in s.itertuples()]
        bars = ax.barh(labels, s["count"], height=0.55, color=[STATUS.get(v, INK_2) for v in s.severity], zorder=2)
        for b, c in zip(bars, s["count"]):
            ax.annotate(str(c), (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, s["count"].max() * 1.2)
        _int_axis(ax.xaxis)
        handles = [plt.Rectangle((0, 0), 1, 1, color=STATUS[k]) for k in ("error", "warning")]
        ax.legend(handles, ["error", "warning"], frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1), fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("issues")
    ax.set_title("Issues by check")
    return fig


def fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _b64(data: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


# ---- flagged image previews ------------------------------------------------------
def render_preview(ds: Dataset, file_name: str, flagged_boxes: list[str] | None = None, max_side: int = 360) -> bytes | None:
    """JPEG thumbnail of one image with its boxes drawn (None if the file is unavailable)."""
    if ds.images_dir is None:
        return None
    path = Path(ds.images_dir) / file_name
    if not path.is_file():
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
    draw = ImageDraw.Draw(im)
    rows = ds.annotations[ds.annotations.file_name == file_name]
    lw = max(2, round(max(im.size) / 200))
    for r in rows.itertuples():
        if any(np.isnan(v) for v in (r.x_min, r.y_min, r.w, r.h)):
            continue
        x0, y0 = r.x_min, r.y_min
        x1, y1 = x0 + max(r.w, 1), y0 + max(r.h, 1)
        out = r.x_min < 0 or r.y_min < 0 or x1 > im.width or y1 > im.height or r.w <= 0 or r.h <= 0
        color = STATUS["error"] if out else SERIES
        draw.rectangle([x0, y0, x1, y1], outline=color, width=lw)
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


# ---- build ---------------------------------------------------------------------
def build_report(
    ds: Dataset,
    out_path: str | Path,
    *,
    issues: pd.DataFrame | None = None,
    metrics: Metrics | None = None,
    title: str | None = None,
    min_samples: int = 10,
    imbalance_threshold: float = 10.0,
    max_previews: int = 8,
    max_issue_rows: int = 500,
    save_charts_dir: str | Path | None = None,
) -> Path:
    """Run checks + metrics (unless given) and write a self-contained HTML report."""
    out_path = Path(out_path)
    issues = run_all_checks(ds) if issues is None else issues
    m = metrics or compute_metrics(ds, imbalance_threshold=imbalance_threshold, min_samples=min_samples)

    charts = [
        ("class_distribution", "Class distribution", chart_class_distribution(m, min_samples)),
        ("issues", "Issues by check", chart_issues(issues)),
        ("box_size", "Box size", chart_box_size(m)),
        ("size_by_class", "Size coverage per class", chart_size_buckets_by_class(m)),
        ("aspect_ratio", "Aspect ratio", chart_aspect_ratio(m)),
        ("objects_per_image", "Objects per image", chart_objects_per_image(m)),
        ("box_centers", "Box centres", chart_box_centers(m)),
    ]
    rendered = []
    if save_charts_dir:
        save_charts_dir = Path(save_charts_dir)
        save_charts_dir.mkdir(parents=True, exist_ok=True)
    for key, label, fig in charts:
        png = fig_to_png(fig)
        if save_charts_dir:
            (save_charts_dir / f"{key}.png").write_bytes(png)
        rendered.append({"key": key, "label": label, "src": _b64(png)})

    # previews of images with errors (first ones in sorted order)
    previews = []
    errs = issues[issues.severity == "error"] if not issues.empty else issues
    known = set(ds.images.file_name)
    for fname, g in (errs.groupby("file_name", sort=True) if not errs.empty else []):
        if len(previews) >= max_previews:
            break
        if fname not in known:
            continue
        jpg = render_preview(ds, fname)
        if jpg:
            previews.append({"file_name": fname, "src": _b64(jpg, "image/jpeg"), "checks": sorted(set(g.check))})

    n_err = int((issues.severity == "error").sum()) if not issues.empty else 0
    n_warn = int((issues.severity == "warning").sum()) if not issues.empty else 0
    bad_images = issues.file_name.nunique() if not issues.empty else 0

    env = Environment(loader=PackageLoader("dataset_qa", "templates"), autoescape=select_autoescape(["html"]))
    html = env.get_template("report.html").render(
        title=title or "Dataset QA report",
        generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        version=__version__,
        fmt=ds.fmt,
        m=m,
        n_err=n_err,
        n_warn=n_warn,
        bad_images=bad_images,
        warnings=m.warnings,
        charts=rendered,
        class_rows=m.class_counts.to_dict(orient="records"),
        summary_rows=summarize(issues).to_dict(orient="records"),
        issue_rows=issues.head(max_issue_rows).to_dict(orient="records"),
        n_issues=len(issues),
        max_issue_rows=max_issue_rows,
        previews=previews,
        descriptions=CHECK_DESCRIPTIONS,
        min_samples=min_samples,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
