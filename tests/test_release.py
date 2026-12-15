"""Checks of the published model, the results and the data split. CI runs them before every update of the live app."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from app import MODEL_PATH, get_predictor
from utils.checkpoint import find_model, load_checkpoint
from utils.predictor import read_image


@pytest.fixture(scope="module")
def predictor():
    return get_predictor(MODEL_PATH)


def _metrics(split):
    return json.loads(Path(f"results/{split}/metrics.json").read_text())


# ------------------- MODEL -------------------

def test_the_results_belong_to_the_published_model():
    checkpoint = load_checkpoint(find_model(MODEL_PATH, config.MODEL_REPO, config.MODEL_VERSION))
    assert checkpoint["epoch"] == _metrics("val")["epoch"] == _metrics("test")["epoch"]
    assert checkpoint["metrics"]["lesion_dice"] == pytest.approx(_metrics("val")["metrics"]["lesion_dice"], abs=1e-3)


@pytest.mark.parametrize("path", sorted(Path("test_images").glob("*.png")), ids=lambda path: path.stem)
def test_sample_scans_never_get_a_wrong_class(predictor, path):
    result = predictor.predict(read_image(path))
    assert result["uncertain"] or result["class"] == path.stem.split("_")[0]


def test_clear_sample_scans_get_a_class(predictor):
    for name in ["benign_53", "benign_75", "malignant_19"]:
        result = predictor.predict(read_image(f"test_images/{name}.png"))
        assert not result["uncertain"] and 1 < result["mask_coverage"] < 30


def test_an_image_that_is_not_a_scan_is_refused(predictor):
    noise = np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8)
    with pytest.raises(ValueError, match="does not look like the ultrasound images"):
        predictor.predict(noise)


# ------------------- RESULTS -------------------

@pytest.mark.parametrize("name, minimum", [("lesion_dice", 0.70), ("macro_f1", 0.80), ("malignant_recall", 0.80)])
def test_the_model_is_good_enough_on_the_validation_set(name, minimum):
    assert _metrics("val")["metrics"][name] >= minimum


@pytest.mark.parametrize("path", ["README.md", "huggingface/MODEL_CARD.md"])
def test_the_written_results_are_up_to_date(path):
    text = Path(path).read_text(encoding="utf-8")
    metrics = _metrics("test")["metrics"]
    for title, name in [("Lesion Dice", "lesion_dice"), ("Lesion IoU", "lesion_iou"), ("Accuracy", "accuracy"),
                        ("Macro F1", "macro_f1"), ("Malignant recall", "malignant_recall"),
                        ("Malignant AUC", "malignant_auc")]:
        assert re.search(rf"\| {title} \| \**{metrics[name]:.3f}\b", text), title


# ------------------- DATA SPLIT -------------------

def test_no_scan_is_in_two_splits():
    df = pd.read_csv("data/splits.csv")
    used = df[df["split"] != "excluded"]
    assert used["name"].is_unique
    assert (used.groupby("group")["split"].nunique() == 1).all()
    assert (used[used["split"] != "test"].groupby("group")["fold"].nunique() == 1).all()


def test_published_copies_are_in_the_same_split():
    used = pd.read_csv("data/splits.csv").query("split != 'excluded'").set_index("name")
    copies = pd.read_csv("data/published_duplicates.csv").query("name in @used.index")
    copies["split"] = used.loc[copies["name"], "split"].to_numpy()
    assert len(copies) > 100
    assert (copies.groupby("group")["split"].nunique() == 1).all()
