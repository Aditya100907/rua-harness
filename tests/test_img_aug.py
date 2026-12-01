import pytest

torch = pytest.importorskip("torch")   # CI runs without torch; full runs use the dem env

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


def test_pre_task_names():
    from policy import paths
    assert paths.is_pre_task("OpenDrawer__pre") and not paths.is_pre_task("OpenDrawer")
    assert paths.source_task("OpenDrawer__pre") == "OpenDrawer"


def test_scene_presets():
    from policy.sim import scene_factor_kwargs
    k = scene_factor_kwargs("new_layout")
    assert all(l > 10 and s <= 10 for l, s in k["layout_and_style_ids"]) and k["obj_instance_split"] == "target"
    k = scene_factor_kwargs("heldout_pre")
    assert all(l > 45 and s > 45 for l, s in k["layout_and_style_ids"]) and k["obj_instance_split"] == "pretrain"
