import numpy as np
import pytest
import torch

from config import get_config
from data.prepare import prepare_dataset
from models.unet import MultiTaskUNet
from utils.checkpoint import load_checkpoint
from utils.predictor import Predictor, read_image
from utils.scan_check import add_scan_check, find_confidence_limit, scan_distance
from utils.trainer import train_model


@pytest.fixture(scope="module")
def trained(tmp_path_factory, request):
    """A small model that was trained and prepared in the same way as train.py."""
    from tests.conftest import make_raw_dataset
    folder = tmp_path_factory.mktemp("scan")
    raw = make_raw_dataset(folder)
    cfg = get_config(arguments=["--epochs", "3", "--warmup_epochs", "1", "--batch_size", "8",
                                "--image_size", "64", "--device", "cpu"])
    cfg.processed_dir = str(folder / "p")
    df = prepare_dataset(raw, cfg.processed_dir, folder / "s.csv", image_size=64, seed=42)
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    train_model(cfg, train, val, folder / "run")
    path = folder / "run" / "best_model.pth"
    add_scan_check(cfg, path, train, val)
    return path, raw, train


def test_real_scans_are_accepted_and_other_pictures_are_refused(trained):
    path, raw, scans = trained
    predictor = Predictor(path)
    for name, label in list(zip(scans["name"], scans["label"]))[:8]:
        predictor.predict(read_image(raw / label / f"{name}.png"))
    stripes = np.tile(np.repeat([0, 255], 8).astype(np.uint8), (160, 12))
    with pytest.raises(ValueError, match="does not look like"):
        predictor.predict(stripes)


def test_the_check_loads_safely_and_keeps_the_model(trained):
    path, _, _ = trained
    checkpoint = load_checkpoint(path)                 # weights_only, so only plain data is allowed
    assert {"features", "mean", "std", "limit", "min_confidence"} <= set(checkpoint["scan_check"])
    MultiTaskUNet().load_state_dict(checkpoint["model_state_dict"])


def test_a_model_without_the_check_is_not_used(trained, tmp_path):
    checkpoint = load_checkpoint(trained[0])
    del checkpoint["scan_check"]
    torch.save(checkpoint, tmp_path / "old.pth")
    with pytest.raises(ValueError, match="train.py"):
        Predictor(tmp_path / "old.pth")


def test_distance_grows_with_the_difference():
    check = {"features": torch.randn(50, 8), "mean": torch.zeros(8), "std": torch.ones(8)}
    near, far = scan_distance(torch.zeros(1, 8), check), scan_distance(torch.full((1, 8), 9.0), check)
    assert far > 3 * near


def test_confidence_limit_is_the_lowest_one_that_is_right_often_enough():
    labels = np.array([0] * 10)
    top = np.array([0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.5, 0.45])
    correct = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], bool)
    probs = np.stack([np.where(correct, top, 1 - top), np.where(correct, 1 - top, top), np.zeros(10)], axis=1)
    probs[8:] = [[0.3, 0.5, 0.2], [0.3, 0.45, 0.25]]
    assert find_confidence_limit(probs, labels, target=1.0) == pytest.approx(0.7)
    assert find_confidence_limit(probs, labels, target=0.1) == pytest.approx(0.45)
