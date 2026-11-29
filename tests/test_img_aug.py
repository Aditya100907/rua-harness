import torch

from policy.img_aug import augment


def test_shape_range_and_identity():
    x = (torch.rand(4, 2, 64, 64, 3) * 255).to(torch.uint8)
    y = augment(x, p=1.0)
    assert y.shape == x.shape and y.dtype == torch.float32
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
    assert (y - x.float() / 255).abs().mean() > 0.01
    z = augment(x, p=0.0)                       # off: same image (grid_sample identity up to float error)
    assert (z - x.float() / 255).abs().max() < 1e-4


def test_train_flag_parses():
    from policy.train import parse_args
    a = parse_args(["--out", "/tmp/x", "--img-aug", "0.8"])
    assert a.img_aug == 0.8
