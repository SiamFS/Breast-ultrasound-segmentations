import cv2
import numpy as np

from data.prepare import prepare_dataset


def test_prepare_writes_matching_square_images_and_binary_masks(raw_dataset, tmp_path):
    out = tmp_path / "processed"
    df = prepare_dataset(raw_dataset, out, tmp_path / "splits.csv", image_size=64, seed=42)
    assert len(list((out / "images").glob("*.png"))) == len(df) == 36
    for name in df["name"]:
        image = cv2.imread(str(out / "images" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(out / "masks" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        assert image.shape == mask.shape == (64, 64)
        assert set(np.unique(mask)) <= {0, 255}


def test_prepare_twice_gives_the_same_files(raw_dataset, tmp_path):
    out, csv = tmp_path / "processed", tmp_path / "splits.csv"
    prepare_dataset(raw_dataset, out, csv, image_size=64, seed=42)
    first = {p.name: p.read_bytes() for p in out.rglob("*.png")}, csv.read_text()
    prepare_dataset(raw_dataset, out, csv, image_size=64, seed=42)
    assert first == ({p.name: p.read_bytes() for p in out.rglob("*.png")}, csv.read_text())


def test_prepare_never_changes_the_raw_dataset(raw_dataset, tmp_path):
    before = {p: p.read_bytes() for p in raw_dataset.rglob("*.png")}
    prepare_dataset(raw_dataset, tmp_path / "processed", tmp_path / "s.csv", image_size=64, seed=42)
    assert before == {p: p.read_bytes() for p in raw_dataset.rglob("*.png")}
