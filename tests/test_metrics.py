import numpy as np
import pytest
import torch

from utils.metrics import calculate_metrics, confidence_intervals, iou_and_dice


def _box(*slices):
    m = torch.zeros(1, 1, 10, 10)
    for s in slices:
        m[0, 0][s] = 1
    return m


def test_overlap_matches_hand_calculation():
    # 4x4 = 16 px each, sharing 2x4 = 8 px: IoU = 8/24, Dice = 16/32
    true, pred = _box(np.s_[0:4, 0:4]), _box(np.s_[2:6, 0:4])
    iou, dice = iou_and_dice(pred, true)
    assert iou.item() == pytest.approx(1 / 3)
    assert dice.item() == pytest.approx(0.5)


def test_missed_lesion_scores_zero():
    assert iou_and_dice(_box(), _box(np.s_[0:4, 0:4]))[0].item() == 0


def _summary(iou, label, pred):
    iou, label, pred = map(np.array, (iou, label, pred))
    return calculate_metrics(dict(iou=iou, dice=iou, pred_area=(iou > 0).astype(float),
                          label=label, prob=np.eye(3)[pred]))


def test_normal_images_do_not_raise_the_lesion_score():
    """The bug in the old code: an empty normal image counted as a perfect IoU of 1."""
    m = _summary([0.0, 0.0, 0.5], label=[0, 0, 1], pred=[0, 0, 1])
    assert m["lesion_iou"] == pytest.approx(0.5)
    assert m["normal_clean_rate"] == 1.0


def test_classification_numbers_match_hand_calculation():
    # malignant: 2 of 3 found. normal 1/1, benign 1/2. One benign called malignant.
    m = _summary([0] * 6, label=[0, 1, 1, 2, 2, 2], pred=[0, 1, 2, 2, 2, 1])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["malignant_recall"] == pytest.approx(2 / 3)
    assert m["malignant_specificity"] == pytest.approx(2 / 3)
    assert m["confusion"] == [[1, 0, 0], [0, 1, 1], [0, 1, 2]]


def test_metrics_are_plain_numbers_so_checkpoints_load_safely():
    m = _summary([0.5, 0.2, 0.1], label=[0, 1, 2], pred=[0, 1, 2])
    assert all(type(v) is float for k, v in m.items() if k != "confusion")


def _results(iou):
    n = len(iou)
    return dict(iou=iou, dice=iou, pred_area=np.ones(n), label=np.ones(n, int), prob=np.eye(3)[np.ones(n, int)])


def test_confidence_interval_contains_the_average():
    iou = np.random.default_rng(0).normal(0.7, 0.1, 100)
    low, high = confidence_intervals(_results(iou), np.arange(100), rounds=300)["lesion_iou"]
    assert low < iou.mean() < high


def test_copies_of_a_scan_are_not_counted_as_independent():
    iou = np.r_[np.zeros(50), np.ones(50)]             # 50 copies each of two scans
    low, high = confidence_intervals(_results(iou), np.repeat([0, 1], 50), rounds=300)["lesion_iou"]
    assert high - low > 0.9
