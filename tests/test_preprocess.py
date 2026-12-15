import cv2
import numpy as np
import pytest

import os

from data.preprocess import (find_samples, get_dataset_folder, load_combined_mask, load_gray_image,
                             remove_padding, resize_with_padding)


@pytest.mark.parametrize("suffix", ["", "/", "/*/*", "\\*\\*"])
def test_get_dataset_folder_accepts_folder_or_glob(raw_dataset, suffix):
    assert get_dataset_folder(str(raw_dataset) + suffix) == str(raw_dataset)


def test_get_dataset_folder_rejects_wrong_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="benign"):
        get_dataset_folder(tmp_path / "nope")


def test_find_samples_finds_every_image_once_and_no_masks(raw_dataset):
    samples = find_samples(raw_dataset)
    assert len(samples) == 36
    assert len({s.name for s in samples}) == 36
    assert not any("_mask" in s.name for s in samples)


def test_mask_lookup_does_not_mix_up_similar_names(raw_dataset):
    by_name = {s.name: s for s in find_samples(raw_dataset)}
    assert [os.path.basename(p) for p in by_name["benign (1)"].mask_paths] == ["benign (1)_mask.png"]


def test_missing_mask_is_an_error_not_a_silent_empty_mask(raw_dataset):
    (raw_dataset / "benign" / "benign (3)_mask.png").unlink()
    with pytest.raises(ValueError, match=r"benign \(3\)"):
        find_samples(raw_dataset)


def test_multiple_masks_are_merged(tmp_path):
    a, b = np.zeros((40, 60), np.uint8), np.zeros((40, 60), np.uint8)
    a[5:10, 5:10] = 255
    b[20:30, 40:50] = 255
    cv2.imwrite(str(tmp_path / "a.png"), a)
    cv2.imwrite(str(tmp_path / "b.png"), b)
    merged = load_combined_mask([tmp_path / "a.png", tmp_path / "b.png"], (40, 60))
    assert merged.sum() == 25 * 255 + 100 * 255


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_mask_channel_formats_give_the_same_result(tmp_path, channels):
    m = np.zeros((40, 60), np.uint8)
    m[10:20, 10:30] = 255
    stacked = m if channels == 1 else np.dstack([m] * 3 + [np.full_like(m, 255)] * (channels - 3))
    cv2.imwrite(str(tmp_path / "m.png"), stacked)
    assert np.array_equal(load_combined_mask([tmp_path / "m.png"], (40, 60)), m)


def test_mask_size_mismatch_is_an_error(tmp_path):
    cv2.imwrite(str(tmp_path / "m.png"), np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError, match="size"):
        load_combined_mask([tmp_path / "m.png"], (40, 60))


def test_corrupt_image_is_an_error_naming_the_file(tmp_path):
    (tmp_path / "broken.png").write_bytes(b"not a png")
    with pytest.raises(ValueError, match="broken.png"):
        load_gray_image(tmp_path / "broken.png")


def test_resize_with_padding_keeps_aspect_ratio():
    square = np.zeros((100, 200), np.uint8)
    square[40:60, 90:110] = 255                       # 20 x 20 square
    out = resize_with_padding(square, 256, is_mask=True)
    ys, xs = np.where(out)
    assert out.shape == (256, 256)
    assert abs(np.ptp(ys) - np.ptp(xs)) <= 1


def test_resize_with_padding_keeps_masks_binary():
    m = np.zeros((471, 562), np.uint8)
    cv2.circle(m, (250, 200), 90, 255, -1)
    assert set(np.unique(resize_with_padding(m, 256, is_mask=True))) == {0, 255}


@pytest.mark.parametrize("shape", [(310, 190), (471, 1048), (256, 256), (33, 900)])
def test_remove_padding_returns_to_original_geometry(shape):
    m = np.zeros(shape, np.uint8)
    cv2.rectangle(m, (shape[1] // 4, shape[0] // 4), (shape[1] // 2, shape[0] // 2), 255, -1)
    back = remove_padding(resize_with_padding(m, 256, is_mask=True), shape, is_mask=True)
    assert back.shape == shape
    iou = ((back > 0) & (m > 0)).sum() / ((back > 0) | (m > 0)).sum()
    assert iou > 0.8
