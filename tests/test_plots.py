import numpy as np
import pandas as pd
import pytest

from utils.plots import calibration_groups, plot_folds


def test_calibration_groups_compare_confidence_with_the_real_accuracy():
    confidence = np.array([0.9, 0.5, 0.6, 0.8])
    correct = np.array([True, False, True, True])
    groups = calibration_groups(confidence, correct, num_groups=2)
    assert groups["images"].tolist() == [2, 2]
    assert groups["confidence"].tolist() == pytest.approx([0.55, 0.85])
    assert groups["accuracy"].tolist() == pytest.approx([0.5, 1.0])


def test_calibration_works_with_fewer_images_than_groups():
    assert calibration_groups(np.array([0.7]), np.array([True]), num_groups=5)["images"].tolist() == [1]


def test_fold_plot_is_saved(tmp_path):
    names = ["lesion_dice", "lesion_iou", "accuracy", "macro_f1", "malignant_recall", "malignant_auc"]
    summary = pd.DataFrame(np.random.default_rng(0).uniform(0.6, 0.9, (5, 6)), columns=names)
    plot_folds(summary, tmp_path / "folds.png")
    assert (tmp_path / "folds.png").stat().st_size > 5000
