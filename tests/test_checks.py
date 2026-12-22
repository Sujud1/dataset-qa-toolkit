import numpy as np
import pandas as pd

from dataset_qa.checks import (
    ISSUE_COLUMNS,
    check_duplicates,
    check_out_of_bounds,
    check_tiny_boxes,
    check_unannotated,
    check_zero_size,
    iou_matrix,
    run_all_checks,
    summarize,
    write_issues_csv,
)
from dataset_qa.loaders import load_dataset

from .conftest import write_coco


def test_clean_dataset_has_no_issues(clean_coco):
    issues = run_all_checks(load_dataset(clean_coco))
    assert issues.empty
    assert list(issues.columns) == ISSUE_COLUMNS


def test_dirty_yolo_finds_every_problem(dirty_yolo):
    issues = run_all_checks(load_dataset(dirty_yolo))
    found = {(r.check, r.file_name) for r in issues.itertuples()}
    expected = {
        ("out_of_bounds", "oob.jpg"),
        ("zero_size", "zero.jpg"),
        ("duplicate", "dup.jpg"),
        ("empty_label", "empty.jpg"),
        ("missing_label", "nolabel.jpg"),
        ("malformed_line", "bad.jpg"),
        ("unknown_class", "bad.jpg"),
        ("orphan_label", "ghost.txt"),
    }
    assert expected <= found
    assert ("out_of_bounds", "ok.jpg") not in found
    # errors are sorted before warnings
    sev = issues.severity.tolist()
    assert sev == sorted(sev, key=lambda s: s != "error")


def test_out_of_bounds_tolerance(tmp_path):
    write_coco(tmp_path, {"a.jpg": [(0, [-0.5, 0, 10, 10]), (0, [-5, 0, 10, 10]), (1, [95, 75, 10, 10])]})
    ds = load_dataset(tmp_path)
    assert len(check_out_of_bounds(ds, tol=1.0)) == 2
    assert len(check_out_of_bounds(ds, tol=10.0)) == 0


def test_zero_and_tiny(tmp_path):
    write_coco(tmp_path, {"a.jpg": [(0, [1, 1, 0, 5]), (0, [1, 1, 5, -1]), (0, [1, 1, 2, 2]), (0, [10, 10, 20, 20])]})
    ds = load_dataset(tmp_path)
    assert len(check_zero_size(ds)) == 2
    assert len(check_tiny_boxes(ds, min_size=4)) == 1


def test_duplicates_exact_near_and_different_class(tmp_path):
    write_coco(
        tmp_path,
        {
            "a.jpg": [(0, [10, 10, 20, 20]), (0, [10, 10, 20, 20])],  # exact
            "b.jpg": [(0, [10, 10, 40, 40]), (0, [10.5, 10, 40, 40])],  # near
            "c.jpg": [(0, [10, 10, 20, 20]), (1, [10, 10, 20, 20])],  # different class: fine
            "d.jpg": [(0, [10, 10, 20, 20]), (0, [40, 40, 20, 20])],  # far apart: fine
        },
    )
    dups = check_duplicates(load_dataset(tmp_path), iou_thr=0.95)
    by_file = {d["file_name"]: d for d in dups}
    assert set(by_file) == {"a.jpg", "b.jpg"}
    assert by_file["a.jpg"]["severity"] == "error"
    assert by_file["b.jpg"]["severity"] == "warning"


def test_unannotated_images(tmp_path):
    write_coco(tmp_path, {"a.jpg": [(0, [1, 1, 5, 5])], "bg.jpg": []})
    out = check_unannotated(load_dataset(tmp_path))
    assert [o["file_name"] for o in out] == ["bg.jpg"]


def test_unannotated_skips_already_reported(dirty_yolo):
    out = check_unannotated(load_dataset(dirty_yolo))
    assert {o["file_name"] for o in out}.isdisjoint({"empty.jpg", "nolabel.jpg"})


def test_iou_matrix():
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [5, 0, 10, 10], [100, 100, 1, 1]], float)
    m = iou_matrix(b)
    assert m[0, 1] == 1.0
    assert abs(m[0, 2] - 50 / 150) < 1e-9
    assert m[0, 3] == 0.0


def test_summary_and_csv(dirty_yolo, tmp_path):
    issues = run_all_checks(load_dataset(dirty_yolo))
    s = summarize(issues)
    assert s["count"].sum() == len(issues)
    assert (s.description != "").all()
    p = write_issues_csv(issues, tmp_path / "out" / "issues.csv")
    back = pd.read_csv(p)
    assert list(back.columns) == ISSUE_COLUMNS
    assert len(back) == len(issues)


def test_summarize_empty():
    assert summarize(pd.DataFrame(columns=ISSUE_COLUMNS)).empty
