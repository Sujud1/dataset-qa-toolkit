import pandas as pd
import pytest

from dataset_qa.loaders import load_dataset
from dataset_qa.split import EMPTY, image_strata, split_summary, stratified_split, write_split

from .conftest import write_coco, write_yolo


@pytest.fixture
def imbalanced(tmp_path):
    imgs = {f"c{i:02d}.jpg": [(0, [1, 1, 10, 10])] for i in range(40)}
    imgs.update({f"d{i:02d}.jpg": [(1, [1, 1, 10, 10]), (0, [20, 20, 10, 10])] for i in range(10)})
    imgs.update({f"e{i:02d}.jpg": [] for i in range(5)})
    write_coco(tmp_path / "ds", imgs)
    return load_dataset(tmp_path / "ds")


def test_strata_use_rarest_class(imbalanced):
    s = image_strata(imbalanced)
    assert s["c00.jpg"] == "0"
    assert s["d00.jpg"] == "1"  # dog is rarer than cat
    assert s["e00.jpg"] == EMPTY


def test_split_ratio_and_stratification(imbalanced):
    a = stratified_split(imbalanced, val=0.2, seed=0)
    assert set(a.unique()) == {"train", "val"}
    assert len(a) == 55
    assert (a == "val").sum() == 11
    strata = image_strata(imbalanced)
    for label, n_val in [("0", 8), ("1", 2), (EMPTY, 1)]:
        assert (a[strata == label] == "val").sum() == n_val


def test_split_is_deterministic(imbalanced):
    assert stratified_split(imbalanced, seed=1).equals(stratified_split(imbalanced, seed=1))
    assert not stratified_split(imbalanced, seed=1).equals(stratified_split(imbalanced, seed=2))


def test_rare_class_in_both_splits(tmp_path):
    imgs = {f"c{i}.jpg": [(0, [1, 1, 5, 5])] for i in range(20)}
    imgs.update({"r1.jpg": [(1, [1, 1, 5, 5])], "r2.jpg": [(1, [1, 1, 5, 5])]})
    write_coco(tmp_path, imgs)
    ds = load_dataset(tmp_path)
    a = stratified_split(ds, val=0.1)
    assert sorted(a[["r1.jpg", "r2.jpg"]]) == ["train", "val"]


def test_bad_ratio(imbalanced):
    with pytest.raises(ValueError):
        stratified_split(imbalanced, val=1.0)


def test_summary_shares_are_close(imbalanced):
    s = split_summary(imbalanced, stratified_split(imbalanced, val=0.2)).set_index("class_name")
    assert abs(s.loc["dog", "train_share"] - s.loc["dog", "val_share"]) < 0.1


def test_write_split_yolo(tmp_path):
    write_yolo(tmp_path / "ds", {f"i{k}.jpg": [f"{k % 2} 0.5 0.5 0.2 0.2"] for k in range(10)})
    ds = load_dataset(tmp_path / "ds")
    a = stratified_split(ds, val=0.2)
    paths = write_split(ds, a, tmp_path / "out")
    train = (tmp_path / "out" / "train.txt").read_text().split()
    val = (tmp_path / "out" / "val.txt").read_text().split()
    assert len(train) == 8 and len(val) == 2
    assert all((tmp_path / "out" / p).is_file() for p in train + val)
    assert set(train).isdisjoint(val)
    # both splits keep the full, identical class list
    for p in paths.values():
        assert (p / "classes.txt").read_text().split() == ["cat", "dog"]
    assert len(list((paths["val"] / "labels").glob("*.txt"))) == 2
    assert pd.read_csv(tmp_path / "out" / "split_summary.csv").shape[0] == 2


def test_write_split_coco_without_copy(clean_coco, tmp_path):
    ds = load_dataset(clean_coco)
    a = stratified_split(ds, val=0.5)
    paths = write_split(ds, a, tmp_path / "out", copy_images=False)
    assert (paths["train"] / "annotations.json").is_file()
    assert not (paths["train"] / "images").exists()
    listed = (tmp_path / "out" / "train.txt").read_text().split()
    assert all(p.endswith(".jpg") and ":" in p or p.startswith("/") for p in listed)
