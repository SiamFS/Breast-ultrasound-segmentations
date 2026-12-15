import pandas as pd
import pytest
import torch

from data.augment import augment_batch
from data.dataset import GPULoader, load_images
from data.prepare import prepare_dataset

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture
def prepared(raw_dataset, tmp_path):
    prepare_dataset(raw_dataset, tmp_path / "p", tmp_path / "s.csv", image_size=64, seed=42)
    return tmp_path / "p", pd.read_csv(tmp_path / "s.csv")


def _tensors(n=10, size=32):
    images = torch.arange(n, dtype=torch.uint8).view(n, 1, 1, 1).expand(n, 1, size, size).clone()
    return images, torch.zeros(n, 1, size, size, dtype=torch.uint8), torch.arange(n) % 3


def test_load_split_matches_labels_and_masks(prepared):
    folder, df = prepared
    rows = df[df["split"] == "train"]
    images, masks, labels = load_images(folder, rows)
    assert images.shape == masks.shape == (len(rows), 1, 64, 64)
    assert images.dtype == masks.dtype == torch.uint8
    assert set(masks.unique().tolist()) == {0, 1}
    assert ((labels == 0) == (masks.flatten(1).sum(1) == 0)).all()     # only normal is empty


def test_load_split_names_a_missing_file(prepared):
    folder, df = prepared
    name = df["name"].iloc[0]
    (folder / "images" / f"{name}.png").unlink()
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        load_images(folder, df)


@pytest.mark.parametrize("device", DEVICES)
def test_batches_cover_every_image_once_in_order(device):
    seen = torch.cat([b[0][:, 0, 0, 0] for b in GPULoader(*_tensors(), 4, device)])
    assert seen.device.type == device
    assert torch.allclose(seen.cpu() * 255, torch.arange(10.0))


def test_shuffled_batches_still_cover_every_image_and_change_each_epoch():
    loader = GPULoader(*_tensors(32), 4, "cpu", train=True, seed=0, augment=False)
    a, b = ([round(v.item() * 255) for x in loader for v in x[0][:, 0, 0, 0]] for _ in range(2))
    assert sorted(a) == sorted(b) == list(range(32))
    assert a != b


def test_a_last_training_batch_of_one_is_dropped():
    sizes = [len(b[0]) for b in GPULoader(*_tensors(9), 4, "cpu", train=True)]
    assert sizes == [4, 4]          # BatchNorm cannot train on a single image


@pytest.mark.parametrize("device", DEVICES)
def test_augmentation_keeps_image_and_mask_aligned(device):
    mask = torch.zeros(16, 1, 128, 128, device=device)
    mask[:, :, 30:80, 20:60] = 1
    g = torch.Generator(device).manual_seed(0)
    image, out = augment_batch(mask.clone() * 0.8, mask, g)
    assert set(out.unique().tolist()) == {0.0, 1.0}
    found = (image > 0.35).float()
    iou = (found * out).sum((1, 2, 3)) / ((found + out) > 0).sum((1, 2, 3))
    assert iou.min() > 0.9


def test_augmentation_changes_images_and_stays_in_range():
    x = torch.rand(8, 1, 64, 64)
    out, _ = augment_batch(x, torch.zeros_like(x), torch.Generator().manual_seed(0))
    assert not torch.allclose(out, x)
    assert out.min() >= 0 and out.max() <= 1


def test_evaluation_batches_are_never_augmented():
    x, m, y = _tensors(4)
    (a, _, _), = GPULoader(x, m, y, 4, "cpu")
    assert torch.equal((a * 255).round().to(torch.uint8), x)


def test_stretch_changes_the_aspect_ratio_and_keeps_alignment():
    mask = torch.zeros(64, 1, 128, 128)
    mask[:, :, 44:84, 44:84] = 1                                   # a square
    g = torch.Generator().manual_seed(0)
    image, out = augment_batch(mask * 0.8, mask, g, stretch=0.3)
    area = out.sum((1, 2, 3))
    width = out.amax(2).sum((1, 2))
    height = out.amax(3).sum((1, 2))
    plain = augment_batch(mask * 0.8, mask, torch.Generator().manual_seed(0), stretch=0.0)[1]
    ratio = (width / height).log().abs().mean()
    plain_ratio = (plain.amax(2).sum((1, 2)) / plain.amax(3).sum((1, 2))).log().abs().mean()
    assert area.min() > 0 and ratio > 3 * plain_ratio
    found = (image > 0.35).float()
    assert ((found * out).sum((1, 2, 3)) / ((found + out) > 0).sum((1, 2, 3))).min() > 0.85


@pytest.mark.parametrize("device", DEVICES)
def test_strong_augmentation_changes_size_more_and_keeps_alignment(device):
    mask = torch.zeros(64, 1, 128, 128, device=device)
    mask[:, :, 49:79, 49:79] = 1
    image, out = augment_batch(mask * 0.8, mask, torch.Generator(device).manual_seed(0), strong=True)
    plain = augment_batch(mask * 0.8, mask, torch.Generator(device).manual_seed(0))[1]
    assert out.sum((1, 2, 3)).std() > 1.5 * plain.sum((1, 2, 3)).std()
    assert set(out.unique().tolist()) == {0.0, 1.0} and image.min() >= 0 and image.max() <= 1
    found = (image > 0.35).float()
    assert ((found * out).sum((1, 2, 3)) / ((found + out) > 0).sum((1, 2, 3))).min() > 0.8


def test_strong_augmentation_blurs_some_images_but_not_all():
    x = torch.rand(64, 1, 64, 64)
    detail = lambda im: (im[..., 1:] - im[..., :-1]).abs().mean((1, 2, 3))
    out, _ = augment_batch(x, torch.zeros_like(x), torch.Generator().manual_seed(0), strong=True)
    plain, _ = augment_batch(x, torch.zeros_like(x), torch.Generator().manual_seed(0))
    limit = 0.6 * detail(plain).min()
    assert 5 < (detail(out) < limit).sum() < 50
