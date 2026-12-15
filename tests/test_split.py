import cv2
import numpy as np
import pandas as pd
import pytest

from data.duplicates import make_groups
from data.split import split_dataset


def _copy(root, src, dst_cls, dst, change=lambda im: im):
    d = root / dst_cls
    im = cv2.imread(str(root / src.split()[0] / f"{src}.png"), 0)
    mk = cv2.imread(str(root / src.split()[0] / f"{src}_mask.png"), 0)
    cv2.imwrite(str(d / f"{dst}.png"), change(im))
    cv2.imwrite(str(d / f"{dst}_mask.png"), mk)


def _brighter(im):
    return np.clip(im.astype(int) + 6, 0, 255).astype(np.uint8)


def test_unrelated_images_are_not_grouped(raw_dataset):
    df = split_dataset(raw_dataset)
    assert df["group"].nunique() == len(df)


def test_near_duplicates_share_a_group_and_a_split(raw_dataset):
    _copy(raw_dataset, "benign (1)", "benign", "benign (50)", _brighter)
    df = split_dataset(raw_dataset).set_index("name")
    assert df.loc["benign (1)", "group"] == df.loc["benign (50)", "group"]
    assert df.loc["benign (1)", "split"] == df.loc["benign (50)", "split"]


def _cropped(im):
    h, w = im.shape
    return im[h // 14:, : w - w // 14]


def _rescaled(im):
    return cv2.resize(im, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("change", [_cropped, _rescaled, lambda im: _rescaled(_cropped(im))],
                         ids=["cropped", "rescaled", "both"])
def test_cropped_or_rescaled_copies_are_grouped(raw_dataset, change):
    _copy(raw_dataset, "malignant (1)", "malignant", "malignant (50)", change)
    df = split_dataset(raw_dataset).set_index("name")
    assert df.loc["malignant (1)", "group"] == df.loc["malignant (50)", "group"]
    assert df["group"].nunique() == len(df) - 1


def test_no_group_crosses_splits_or_folds(raw_dataset):
    for i in range(1, 6):
        _copy(raw_dataset, f"benign ({i})", "benign", f"benign ({i + 50})", _brighter)
    used = split_dataset(raw_dataset).query("split != 'excluded'")
    assert used.groupby("group")["split"].nunique().max() == 1
    assert used.groupby("group")["fold"].nunique().max() == 1


def test_conflicting_labels_are_excluded_with_a_reason(raw_dataset):
    _copy(raw_dataset, "benign (2)", "malignant", "malignant (60)", _brighter)
    df = split_dataset(raw_dataset).set_index("name")
    for n in ("benign (2)", "malignant (60)"):
        assert df.loc[n, "split"] == "excluded"
        assert df.loc[n, "reason"] == "label_conflict"


def test_exact_copy_is_dropped_but_one_is_kept(raw_dataset):
    _copy(raw_dataset, "benign (4)", "benign", "benign (70)")
    df = split_dataset(raw_dataset).set_index("name")
    splits = [df.loc["benign (4)", "split"], df.loc["benign (70)", "split"]]
    assert splits.count("excluded") == 1


def test_every_class_is_in_every_split(raw_dataset):
    df = split_dataset(raw_dataset)
    assert set(zip(df["split"], df["label"])) == {
        (s, c) for s in ("train", "val", "test") for c in ("benign", "malignant", "normal")}


def test_split_is_reproducible(raw_dataset):
    assert split_dataset(raw_dataset).equals(split_dataset(raw_dataset))


def test_test_images_have_no_cv_fold(raw_dataset):
    df = split_dataset(raw_dataset)
    assert (df.loc[df["split"] == "test", "fold"] == -1).all()
    assert set(df.loc[df["split"].isin(["train", "val"]), "fold"]) == {0, 1, 2, 3, 4}


def test_grouping_is_transitive():
    linked = np.zeros((4, 4), bool)
    linked[0, 1] = linked[1, 0] = linked[1, 2] = linked[2, 1] = True
    g = make_groups(linked)
    assert g[0] == g[1] == g[2] != g[3]


def test_published_duplicates_are_linked_even_when_they_look_different(raw_dataset, tmp_path):
    listed = tmp_path / "known.csv"
    listed.write_text("group,name\n0,benign (1)\n0,benign (2)\n0,not in dataset\n")
    df = split_dataset(raw_dataset, published_duplicates=listed).set_index("name")
    assert df.loc["benign (1)", "group"] == df.loc["benign (2)", "group"]
    assert df["group"].nunique() == len(df) - 1


def test_the_committed_split_respects_the_published_list():
    df = pd.read_csv("data/splits.csv").set_index("name")
    known = pd.read_csv("data/published_duplicates.csv")
    for _, names in known.groupby("group")["name"]:
        used = df.loc[names].query("split != 'excluded'")
        assert used["split"].nunique() <= 1 and used["fold"].nunique() <= 1, list(names)


def test_published_exclusions_are_removed_and_the_rest_of_the_split_stays_the_same(raw_dataset, tmp_path):
    before = split_dataset(raw_dataset).set_index("name")
    listed = tmp_path / "remove.csv"
    listed.write_text("name,reason\nbenign (3),not_breast\nnormal (2),biopsy_needle\nnot in dataset,not_breast\n")
    after = split_dataset(raw_dataset, published_exclusions=listed).set_index("name")
    assert after.loc["benign (3)", ["split", "fold", "reason"]].tolist() == ["excluded", -1, "not_breast"]
    assert after.loc["normal (2)", ["split", "fold", "reason"]].tolist() == ["excluded", -1, "biopsy_needle"]
    others = before.index.difference(["benign (3)", "normal (2)"])
    assert after.loc[others].equals(before.loc[others])


def test_the_committed_split_has_no_published_exclusions():
    df = pd.read_csv("data/splits.csv").set_index("name")
    listed = pd.read_csv("data/published_exclusions.csv")["name"]
    assert len(listed) == 77 and (df.loc[listed, "split"] == "excluded").all()
