import cv2
import numpy as np
import pytest
import torch

from data.preprocess import resize_with_padding
from utils.scan_check import get_features, scan_distance
from utils.predictor import Predictor, convert_to_gray, draw_lesion, find_scan_area, read_image


def _force(predictor, label, lesion):
    """Fix the two heads, to test how their combination is reported."""
    heads = predictor.model.classifier[-1], predictor.model.final_conv
    for h in heads:
        torch.nn.init.zeros_(h.weight)
        torch.nn.init.zeros_(h.bias)
    heads[0].bias.data[label] = 9
    heads[1].bias.data[:] = 9 if lesion else -9


GRAY = (np.random.default_rng(0).random((120, 200)) * 255).astype(np.uint8)


@pytest.mark.parametrize("image", [
    GRAY, GRAY[..., None], np.dstack([GRAY] * 3), np.dstack([GRAY] * 3 + [np.full_like(GRAY, 255)]),
    GRAY.astype(np.uint16) * 257, GRAY.astype(np.float32) / 255,
], ids=["gray", "1-channel", "bgr", "bgra", "16-bit", "float"])
def test_every_pixel_format_becomes_the_same_gray_image(image):
    out = convert_to_gray(image)
    assert out.dtype == np.uint8 and out.shape == GRAY.shape
    assert np.abs(out.astype(int) - GRAY).max() <= 1


@pytest.mark.parametrize("shape", [(90, 90), (3000, 4000), (900, 310)])
def test_mask_has_the_size_of_the_input(checkpoint, shape):
    r = Predictor(checkpoint, "cpu").predict(np.random.default_rng(0).integers(0, 255, shape, np.uint8))
    assert r["mask"].shape == shape
    assert r["mask"].dtype == bool
    assert sum(r["probabilities"].values()) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("image", [GRAY[:10, :10], GRAY[:40], np.zeros((0, 5), np.uint8)])
def test_unusably_small_image_is_rejected(checkpoint, image):
    with pytest.raises(ValueError, match="small"):
        Predictor(checkpoint, "cpu").predict(image)


def test_blank_image_is_rejected(checkpoint):
    with pytest.raises(ValueError, match="blank"):
        Predictor(checkpoint, "cpu").predict(np.full((100, 100), 7, np.uint8))


def test_image_with_almost_no_contrast_is_rejected(checkpoint):
    with pytest.raises(ValueError, match="contrast"):
        Predictor(checkpoint, "cpu").predict(GRAY // 64)


def test_thin_strip_is_rejected(checkpoint):
    with pytest.raises(ValueError, match="narrow"):
        Predictor(checkpoint, "cpu").predict(np.tile(GRAY[:90], (1, 3)))


def test_image_that_is_too_different_gets_no_class(checkpoint):
    p = Predictor(checkpoint, "cpu")
    p.scan_check["limit"] = 0.0
    with pytest.raises(ValueError, match="Mammograms"):
        p.predict(GRAY)


def test_low_confidence_is_uncertain(checkpoint):
    p = Predictor(checkpoint, "cpu")
    _force(p, 2, True)
    assert not p.predict(GRAY)["uncertain"]
    p.scan_check["min_confidence"] = 1.1
    result = p.predict(GRAY)
    assert result["uncertain"] and "not sure" in " ".join(result["warnings"])


def test_phone_photo_is_turned_upright(tmp_path):
    from PIL import Image
    photo = Image.fromarray(GRAY)
    exif = photo.getexif()
    exif[0x0112] = 6                                            # taken with the phone on its side
    photo.save(tmp_path / "phone.jpg", exif=exif)
    assert read_image(tmp_path / "phone.jpg").shape[:2] == (200, 120)


@pytest.mark.parametrize("content", [b"", b"%PDF-1.4 text", b"\x00" * 128 + b"DICM" + b"\x00" * 50],
                         ids=["empty", "pdf", "dicom"])
def test_files_that_are_not_pictures_are_explained(tmp_path, content):
    (tmp_path / "scan.png").write_bytes(content)
    with pytest.raises(ValueError, match="PNG or JPG"):
        read_image(tmp_path / "scan.png")

@pytest.mark.parametrize("label, lesion, text", [
    (0, True, "disagree"), (2, False, "disagree"), (0, False, None), (2, True, None)])
def test_disagreement_between_the_two_outputs_is_reported(checkpoint, label, lesion, text):
    p = Predictor(checkpoint, "cpu")
    _force(p, label, lesion)
    result = p.predict(GRAY)
    warnings = " ".join(result["warnings"])
    assert (text in warnings) if text else warnings == ""
    assert result["uncertain"] == (text is not None)


def test_colour_photo_gives_a_warning(checkpoint):
    p = Predictor(checkpoint, "cpu")
    photo = np.random.default_rng(0).integers(0, 255, (100, 100, 3), np.uint8)
    assert "color" in " ".join(p.predict(photo)["warnings"])


def test_prediction_uses_the_same_preprocessing_as_training(checkpoint):
    p = Predictor(checkpoint, "cpu")
    x = torch.from_numpy(resize_with_padding(GRAY, 64))[None, None].float() / 255
    with torch.no_grad():
        expected = p.model(x)[1].softmax(1)[0]
    assert list(p.predict(GRAY)["probabilities"].values()) == pytest.approx(expected.tolist(), abs=1e-5)


def test_read_image_handles_bad_files_and_non_ascii_names(tmp_path):
    (tmp_path / "x.png").write_bytes(b"nope")
    with pytest.raises(ValueError, match="x.png"):
        read_image(tmp_path / "x.png")
    cv2.imencode(".png", GRAY)[1].tofile(str(tmp_path / "ছবি.png"))
    assert np.array_equal(read_image(tmp_path / "ছবি.png"), GRAY)


def test_overlay_leaves_pixels_away_from_the_lesion_unchanged():
    mask = np.zeros(GRAY.shape, bool)
    mask[40:60, 50:90] = True
    out = draw_lesion(GRAY, mask)
    assert np.array_equal(out[80:, :, 0], GRAY[80:])
    assert not np.array_equal(out[40:60, 50:90, 0], GRAY[40:60, 50:90])


def test_a_slightly_different_scan_gets_only_the_outline(checkpoint):
    p = Predictor(checkpoint, "cpu")
    _force(p, 2, True)                                               # a clear malignant result
    x = torch.from_numpy(resize_with_padding(GRAY, 64))[None, None].float() / 255
    distance = scan_distance(get_features(p.model, x), p.scan_check).item()

    p.scan_check["limit"] = distance * 1.01
    assert not p.predict(GRAY)["uncertain"]
    p.scan_check["limit"] = distance / 1.04
    result = p.predict(GRAY)
    assert result["uncertain"] and result["mask"].any()
    assert "only the marked area" in " ".join(result["warnings"])
    p.scan_check["limit"] = distance / 1.2
    with pytest.raises(ValueError, match="does not look like"):
        p.predict(GRAY)


def test_white_borders_do_not_change_the_result(checkpoint):
    p = Predictor(checkpoint, "cpu")
    scan = np.random.default_rng(1).integers(0, 200, (120, 160), np.uint8)
    framed = np.full((150, 200), 255, np.uint8)
    framed[10:130, 25:185] = scan
    plain, result = p.predict(scan), p.predict(framed)
    assert result["probabilities"] == pytest.approx(plain["probabilities"])
    assert result["mask"].shape == framed.shape                      # same size as the uploaded image
    assert np.array_equal(result["mask"][10:130, 25:185], plain["mask"])
    assert result["mask"].sum() == plain["mask"].sum()
    assert result["mask_coverage"] == pytest.approx(plain["mask_coverage"])


def test_only_white_at_the_edge_is_a_border():
    scan = np.random.default_rng(1).integers(0, 200, (120, 160), np.uint8)
    scan[:, 70:80] = 255                                             # white in the middle stays
    assert find_scan_area(scan) == (0, 120, 0, 160)
    assert find_scan_area(np.full((100, 90), 255, np.uint8)) == (0, 100, 0, 90)
    assert find_scan_area(np.zeros((100, 90), np.uint8)) == (0, 100, 0, 90)
