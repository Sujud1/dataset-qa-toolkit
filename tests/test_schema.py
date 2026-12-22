import math

from dataset_qa.schema import COLUMNS, Dataset, empty_frame, issue, make_frame


def test_make_frame_fills_missing_columns_and_types():
    df = make_frame([{"file_name": "a.jpg", "width": "100", "height": 80, "class_id": 1, "x_min": 1, "y_min": 2, "w": 3, "h": 4}])
    assert list(df.columns) == COLUMNS
    assert df.width.dtype.kind in "if" and df.width[0] == 100
    assert math.isnan(df.image_id[0])


def test_empty_frame():
    df = make_frame([])
    assert list(df.columns) == COLUMNS and df.empty
    assert list(empty_frame().columns) == COLUMNS


def test_dataset_views():
    df = make_frame(
        [
            {"image_id": 1, "file_name": "a.jpg", "width": 10, "height": 10, "class_id": 0, "x_min": 0, "y_min": 0, "w": 1, "h": 1},
            {"image_id": 1, "file_name": "a.jpg", "width": 10, "height": 10, "class_id": 0, "x_min": 2, "y_min": 2, "w": 1, "h": 1},
            {"image_id": 2, "file_name": "b.jpg", "width": 10, "height": 10},
        ]
    )
    ds = Dataset(df=df, classes={0: "x"}, fmt="coco")
    assert len(ds.annotations) == 2
    assert list(ds.images.file_name) == ["a.jpg", "b.jpg"]
    assert ds.load_issues == [] and ds.images_dir is None


def test_issue_shape():
    assert issue("a.jpg", "zero_size", "error", "d") == {"file_name": "a.jpg", "check": "zero_size", "severity": "error", "detail": "d"}
