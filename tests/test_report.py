import base64
import re

from dataset_qa.loaders import load_dataset
from dataset_qa.metrics import compute_metrics
from dataset_qa.report import (
    build_report,
    chart_box_centers,
    chart_class_distribution,
    chart_issues,
    fig_to_png,
    render_preview,
)

from .conftest import write_coco

PNG_MAGIC = b"\x89PNG"


def test_report_is_self_contained(dirty_yolo, tmp_path):
    out = build_report(load_dataset(dirty_yolo), tmp_path / "r" / "report.html", save_charts_dir=tmp_path / "charts")
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    imgs = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    assert len(imgs) == 7
    assert all(base64.b64decode(i).startswith(PNG_MAGIC) for i in imgs)
    # no external resources
    assert "http://" not in html and "https://" not in html
    # issues and gaps show up
    for word in ("out_of_bounds", "zero_size", "missing_label", "Gaps in the data"):
        assert word in html
    assert len(list((tmp_path / "charts").glob("*.png"))) == 7


def test_report_has_error_previews(dirty_yolo, tmp_path):
    html = build_report(load_dataset(dirty_yolo), tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Images with errors" in html
    assert "data:image/jpeg;base64," in html


def test_report_clean_dataset(clean_coco, tmp_path):
    html = build_report(load_dataset(clean_coco), tmp_path / "r.html", min_samples=1).read_text(encoding="utf-8")
    assert "No issues found" in html
    assert "Images with errors" not in html


def test_charts_handle_empty_dataset(tmp_path):
    write_coco(tmp_path, {"a.jpg": []})
    ds = load_dataset(tmp_path)
    m = compute_metrics(ds)
    import pandas as pd

    for fig in (chart_class_distribution(m), chart_box_centers(m), chart_issues(pd.DataFrame(columns=["file_name", "check", "severity", "detail"]))):
        assert fig_to_png(fig).startswith(PNG_MAGIC)
    build_report(ds, tmp_path / "empty.html")  # must not raise


def test_render_preview(clean_coco):
    ds = load_dataset(clean_coco)
    jpg = render_preview(ds, "a.jpg")
    assert jpg and jpg[:2] == b"\xff\xd8"
    assert render_preview(ds, "missing.jpg") is None
