import cv2
import numpy as np
import pytest
import torch

from models.unet import MultiTaskUNet
from utils.checkpoint import save_checkpoint


def _speckle(rng, h, w):
    """Random texture at two scales, so that different images are genuinely different."""
    def noise(n):
        return cv2.resize(rng.integers(20, 200, (n, n), dtype=np.uint8), (w, h),
                          interpolation=cv2.INTER_CUBIC).astype(float)
    return (0.5 * noise(8) + 0.5 * noise(30)).clip(0, 255).astype(np.uint8)


def make_raw_dataset(folder):
    """A small BUSI-style folder: 12 benign, 12 malignant, 12 normal, non-square images."""
    rng = np.random.default_rng(0)
    root = folder / "Dataset_BUSI_with_GT"
    for cls in ("benign", "malignant", "normal"):
        (root / cls).mkdir(parents=True)
        for i in range(1, 13):
            h, w = int(rng.integers(90, 140)), int(rng.integers(150, 220))
            mask = np.zeros((h, w), np.uint8)
            if cls != "normal":
                cv2.ellipse(mask, (w // 2, h // 2), (w // 6, h // 5), 0, 0, 360, 255, -1)
            cv2.imwrite(str(root / cls / f"{cls} ({i}).png"), _speckle(rng, h, w))
            cv2.imwrite(str(root / cls / f"{cls} ({i})_mask.png"), mask)
    return root


@pytest.fixture
def raw_dataset(tmp_path):
    return make_raw_dataset(tmp_path)


@pytest.fixture
def checkpoint(tmp_path):
    """An untrained model that accepts every image, to test the other steps."""
    torch.manual_seed(0)
    check = {"features": torch.zeros(5, 1536), "mean": torch.zeros(1536), "std": torch.ones(1536),
             "limit": 1e9, "min_confidence": 0.0}
    save_checkpoint(tmp_path / "m.pt", {"model_state_dict": MultiTaskUNet().state_dict(), "image_size": 64,
                                        "epoch": 1, "metrics": {}, "scan_check": check})
    return tmp_path / "m.pt"
