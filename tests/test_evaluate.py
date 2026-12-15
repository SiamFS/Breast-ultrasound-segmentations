import numpy as np
import pandas as pd
import pytest

from config import get_config
from data.prepare import prepare_dataset
from data.split import get_fold
from utils.evaluator import evaluate_model, pick_examples
from utils.trainer import train_model


def test_fold_rows_never_contain_test_or_excluded_images(raw_dataset, tmp_path):
    df = prepare_dataset(raw_dataset, tmp_path / "p", tmp_path / "s.csv", image_size=32, seed=42)
    seen = []
    for fold in range(5):
        tr, va = get_fold(df, fold)
        assert set(tr["split"]) | set(va["split"]) <= {"train", "val"}
        assert not set(tr["group"]) & set(va["group"])
        assert len(tr) + len(va) == df["split"].isin(["train", "val"]).sum()
        seen += va["name"].tolist()
    assert len(seen) == len(set(seen))


def test_unknown_fold_is_rejected():
    with pytest.raises(ValueError, match="fold"):
        get_fold(pd.DataFrame({"split": ["train"], "fold": [1]}), 7)


def test_evaluate_saves_metrics_intervals_and_per_image_rows(raw_dataset, tmp_path):
    cfg = get_config(arguments=["--epochs", "1", "--warmup_epochs", "1", "--batch_size", "8",
                                "--image_size", "32", "--device", "cpu"])
    cfg.processed_dir = str(tmp_path / "p")
    df = prepare_dataset(raw_dataset, cfg.processed_dir, tmp_path / "s.csv", image_size=32, seed=42)
    train_model(cfg, *get_fold(df, 0), tmp_path / "run")
    rows = df[df["split"] == "test"]
    metrics, intervals = evaluate_model(cfg, tmp_path / "run" / "best_model.pth", rows, tmp_path / "out")
    low, high = intervals["lesion_dice"]
    assert low <= metrics["lesion_dice"] <= high
    table = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert table["name"].tolist() == rows["name"].tolist()
    assert np.allclose(table[["prob_normal", "prob_benign", "prob_malignant"]].sum(axis=1), 1, atol=1e-4)
    for name in ["confusion_matrix", "roc_curves", "calibration", "dice", "examples", "training_curves"]:
        assert (tmp_path / "out" / f"{name}.png").stat().st_size > 5000, name
    missed = (table["label"] == "malignant") & (table["prediction"] != "malignant")
    assert (tmp_path / "out" / "missed_malignant.png").exists() == missed.any()
    assert (table.loc[table["label"] == "normal", "true_area"] == 0).all()
    assert table.loc[table["label"] != "normal", "true_area"].between(0.01, 0.5).all()


def test_evaluating_on_training_images_is_refused(raw_dataset, tmp_path):
    cfg = get_config(arguments=["--epochs", "1", "--warmup_epochs", "1", "--batch_size", "8",
                                "--image_size", "32", "--device", "cpu", "--fold", "2"])
    cfg.processed_dir = str(tmp_path / "p")
    df = prepare_dataset(raw_dataset, cfg.processed_dir, tmp_path / "s.csv", image_size=32, seed=42)
    train_model(cfg, *get_fold(df, 2), tmp_path / "run")
    model_path = tmp_path / "run" / "best_model.pth"
    with pytest.raises(ValueError, match="--fold 2"):
        evaluate_model(cfg, model_path, get_fold(df, 0)[1], tmp_path / "out")
    evaluate_model(cfg, model_path, get_fold(df, 2)[1], tmp_path / "out")
    evaluate_model(cfg, model_path, df[df["split"] == "test"], tmp_path / "out")


def test_examples_are_the_best_middle_and_worst_dice_of_each_lesion_class():
    table = pd.DataFrame({"label": ["benign"] * 5 + ["malignant"] * 3 + ["normal"],
                          "dice": [0.9, 0.1, 0.5, 0.7, 0.3, 0.2, 0.8, 0.6, 1.0]})
    assert pick_examples(table) == [0, 2, 1, 6, 7, 5]


def test_examples_work_when_a_class_is_missing_or_has_one_image():
    assert pick_examples(pd.DataFrame({"label": ["normal", "benign"], "dice": [0.0, 0.4]})) == [1]
    assert pick_examples(pd.DataFrame({"label": ["normal"], "dice": [0.0]})) == []


def test_old_missed_malignant_plot_is_removed(raw_dataset, tmp_path):
    cfg = get_config(arguments=["--epochs", "1", "--warmup_epochs", "1", "--batch_size", "8",
                                "--image_size", "32", "--device", "cpu"])
    cfg.processed_dir = str(tmp_path / "p")
    df = prepare_dataset(raw_dataset, cfg.processed_dir, tmp_path / "s.csv", image_size=32, seed=42)
    train_model(cfg, *get_fold(df, 0), tmp_path / "run")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "missed_malignant.png").write_bytes(b"old")
    rows = df[(df["split"] == "test") & (df["label"] == "benign")]          # nothing malignant
    evaluate_model(cfg, tmp_path / "run" / "best_model.pth", rows, tmp_path / "out")
    assert not (tmp_path / "out" / "missed_malignant.png").exists()
