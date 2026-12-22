import json

import pandas as pd
import pytest

from dataset_qa import preannotate as pa
from dataset_qa.cli import build_parser, main


def test_help_lists_all_commands(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for cmd in ("check", "report", "convert", "split", "preannotate"):
        assert cmd in out


def test_check_clean_exit_0(clean_coco, tmp_path, capsys):
    assert main(["check", str(clean_coco), "--out", str(tmp_path / "i.csv")]) == 0
    assert "No issues found" in capsys.readouterr().out
    assert pd.read_csv(tmp_path / "i.csv").empty


def test_check_dirty_exit_1_and_csv(dirty_yolo, tmp_path, capsys):
    out = tmp_path / "issues.csv"
    assert main(["check", str(dirty_yolo), "-o", str(out)]) == 1
    text = capsys.readouterr().out
    assert "out_of_bounds" in text and "errors" in text
    df = pd.read_csv(out)
    assert {"missing_label", "zero_size", "duplicate"} <= set(df.check)
    assert main(["check", str(dirty_yolo), "-o", str(out), "--fail-on", "never"]) == 0


def test_check_fail_on_warning(tmp_path):
    from .conftest import write_coco

    write_coco(tmp_path, {"a.jpg": [(0, [1, 1, 10, 10])], "bg.jpg": []})
    assert main(["check", str(tmp_path), "-o", str(tmp_path / "i.csv")]) == 0
    assert main(["check", str(tmp_path), "-o", str(tmp_path / "i.csv"), "--fail-on", "warning"]) == 1


def test_report(dirty_yolo, tmp_path, capsys):
    out = tmp_path / "r.html"
    assert main(["report", str(dirty_yolo), "-o", str(out), "--charts-dir", str(tmp_path / "c"), "--min-samples", "3"]) == 0
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert "[gap]" in capsys.readouterr().out
    assert len(list((tmp_path / "c").glob("*.png"))) == 7


def test_convert_round_trip(clean_coco, tmp_path, capsys):
    assert main(["convert", str(clean_coco), "--to", "yolo", "-o", str(tmp_path / "y")]) == 0
    assert main(["convert", str(tmp_path / "y"), "--to", "coco", "-o", str(tmp_path / "c"), "--no-images"]) == 0
    coco = json.loads((tmp_path / "c" / "annotations.json").read_text())
    assert len(coco["annotations"]) == 5
    assert not (tmp_path / "c" / "images").exists()


def test_split(clean_coco, tmp_path, capsys):
    assert main(["split", str(clean_coco), "-o", str(tmp_path / "s"), "--val", "0.25", "--out-format", "yolo"]) == 0
    assert "train" in capsys.readouterr().out
    assert (tmp_path / "s" / "train" / "labels").is_dir()
    n = len((tmp_path / "s" / "train.txt").read_text().split()) + len((tmp_path / "s" / "val.txt").read_text().split())
    assert n == 4


def test_preannotate_with_fake_detector(tmp_path, monkeypatch, capsys):
    from PIL import Image

    (tmp_path / "imgs").mkdir()
    Image.new("RGB", (100, 100)).save(tmp_path / "imgs" / "x.jpg")
    monkeypatch.setattr(pa, "make_detector", lambda *a, **k: (lambda img: [(10, 10, 30, 30, 0.9)]))
    assert main(["preannotate", str(tmp_path / "imgs"), "-o", str(tmp_path / "d.json")]) == 0
    assert "1 draft boxes in 1/1 images" in capsys.readouterr().out
    assert json.loads((tmp_path / "d.json").read_text())["annotations"][0]["draft"] is True


def test_missing_dataset_is_a_clean_error(tmp_path, capsys):
    assert main(["check", str(tmp_path / "nope")]) == 2
    assert "error" in capsys.readouterr().err


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
