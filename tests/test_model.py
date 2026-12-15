import pytest
import torch

from models.unet import MultiTaskUNet


def test_architecture_is_the_original_one():
    """Layer sizes of version 1. A change here means it is no longer the same model."""
    model = MultiTaskUNet()
    assert sum(p.numel() for p in model.parameters()) == 31_699_268
    assert [m.out_features for m in model.classifier if hasattr(m, "out_features")] == [512, 256, 3]


def test_output_shapes():
    model = MultiTaskUNet().eval()
    with torch.no_grad():
        mask, cls = model(torch.rand(2, 1, 64, 96))
    assert mask.shape == (2, 1, 64, 96)
    assert cls.shape == (2, 3)


def test_outputs_are_float32_logits_under_mixed_precision():
    model = MultiTaskUNet().eval()
    torch.nn.init.constant_(model.final_conv.bias, -50)      # a sigmoid could not output this
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        mask, cls = model(torch.rand(1, 1, 64, 64))
    assert mask.dtype == cls.dtype == torch.float32
    assert mask.max() < -10


def test_every_parameter_gets_a_gradient():
    model = MultiTaskUNet()
    mask, cls = model(torch.rand(2, 1, 64, 64))
    (mask.mean() + cls.mean()).backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_wrong_input_size_gives_a_clear_error():
    with pytest.raises(ValueError, match="multiple of 16"):
        MultiTaskUNet()(torch.rand(1, 1, 60, 64))
