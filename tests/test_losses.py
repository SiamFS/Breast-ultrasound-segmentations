import torch

from models.losses import MultiTaskLoss, dice_loss, get_class_weights


def _perfect(mask):
    return torch.where(mask > 0, 20.0, -20.0)


def test_perfect_prediction_has_almost_no_loss_and_wrong_has_a_lot():
    mask = torch.zeros(2, 1, 16, 16)
    mask[0, :, 4:8, 4:8] = 1
    y = torch.tensor([1, 0])
    logits = torch.tensor([[-20.0, 20, -20], [20, -20, -20]])
    loss = MultiTaskLoss()
    assert loss(_perfect(mask), logits, mask, y)["loss"] < 1e-3
    assert loss(-_perfect(mask), -logits, mask, y)["loss"] > 1


def test_normal_only_batch_is_finite_and_has_a_gradient():
    mask = torch.zeros(4, 1, 16, 16)
    out = torch.zeros(4, 1, 16, 16, requires_grad=True)
    cls = torch.zeros(4, 3, requires_grad=True)
    MultiTaskLoss()(out, cls, mask, torch.zeros(4, dtype=torch.long))["loss"].backward()
    assert out.grad.isfinite().all() and out.grad.abs().sum() > 0


def test_small_lesion_counts_as_much_as_a_large_one():
    """Dice is averaged per image, so a missed small lesion is not hidden by a large one."""
    small, large = torch.zeros(1, 1, 64, 64), torch.zeros(1, 1, 64, 64)
    small[..., :4, :4] = 1
    large[..., :40, :40] = 1
    masks = torch.cat([small, large])
    miss_small, miss_large = _perfect(masks), _perfect(masks)
    miss_small[0] = -20
    miss_large[1] = -20
    assert abs(dice_loss(miss_small, masks) - dice_loss(miss_large, masks)) < 0.05


def test_class_weights_are_inverse_to_frequency_with_mean_one():
    w = get_class_weights(torch.tensor([0] * 10 + [1] * 40 + [2] * 20))
    assert torch.allclose(w / w[0], torch.tensor([1, 0.25, 0.5]))
    assert torch.isclose(w.mean(), torch.tensor(1.0))


def test_dice_ignores_images_without_a_lesion():
    masks = torch.zeros(2, 1, 64, 64)
    masks[0, :, 10:30, 10:30] = 1
    out = _perfect(masks)
    out[1] = -1.0                   # normal image: correct mask, modest confidence
    assert dice_loss(out, masks) < 0.01
    assert dice_loss(out[1:], masks[1:]) == 0
