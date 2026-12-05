"""points_3d_pmdist (Table 2 clean control): 5-channel image, widened stem equal to the 3-channel net at init,
no point tokens, save/load round trip."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_pmdist_image_channels():
    from policy.variants import distmap_to_image, pmdist_to_image, pointmap_to_image
    rng = np.random.default_rng(0)
    pm = rng.uniform(-1, 1, (3, 16, 16))
    img = pmdist_to_image(pm, np.array([0.3, 0.0, 0.1]), None)
    assert img.shape == (16, 16, 5) and img.dtype == np.uint8
    assert np.array_equal(img[..., :3], pointmap_to_image(pm))
    assert np.array_equal(img[..., 3:], distmap_to_image(pm, np.array([0.3, 0.0, 0.1]), None)[..., :2])
    assert (img[..., 4] == 0).all()                    # absent place point -> 0


def test_prep_images_5ch():
    from policy.variants import prep_images
    x = np.random.default_rng(0).integers(0, 255, (2, 2, 64, 64, 5), dtype=np.uint8)
    y = prep_images(torch.as_tensor(x), size=32)
    assert y.shape == (2, 2, 5, 32, 32) and float(y.max()) <= 1.0
    z = prep_images(np.zeros((2, 64, 64, 3), np.uint8), size=32)
    assert z.shape == (2, 3, 32, 32)


def test_widened_stem_matches_3ch_at_init(tmp_path):
    from policy.model import build_policy, load_policy
    from policy.variants import pointmap_to_image
    pol = build_policy("points_3d_pmdist", offline=True).eval()
    assert pol.geo is None
    conv = next(m for m in pol.vision.modules() if isinstance(m, torch.nn.Conv2d))
    assert conv.in_channels == 5 and float(conv.weight[:, 3:].detach().abs().sum()) == 0.0
    x3 = torch.rand(1, 2, 3, 64, 64)
    x5 = torch.cat([x3, torch.rand(1, 2, 2, 64, 64)], 2)
    v5 = pol.encode_vision(x5)
    # the same encoder with the distance channels removed: identical tokens at init
    import copy
    ref = copy.deepcopy(pol.vision)
    c = next(m for m in ref.modules() if isinstance(m, torch.nn.Conv2d))
    new = torch.nn.Conv2d(3, c.out_channels, c.kernel_size, c.stride, bias=c.bias is not None)
    with torch.no_grad():
        new.weight.copy_(c.weight[:, :3]); new.bias.copy_(c.bias)
    for m in ref.modules():
        for n, ch in m.named_children():
            if ch is c:
                setattr(m, n, new)
    ref.px_mean, ref.px_std = ref.px_mean[:, :3], ref.px_std[:, :3]
    v3 = ref(x3.reshape(2, 3, 64, 64)).reshape(1, -1, v5.shape[-1])
    assert torch.allclose(v5, v3, atol=1e-5)
    # mse conditioning path with no point tokens
    d = pol.language.embed_dim
    lang = (torch.zeros(1, 4, d), torch.ones(1, 4, dtype=torch.bool))
    cond = pol._cond(v5, torch.zeros(1, 16), None, lang, None, None)
    assert cond is not None
    p = tmp_path / "ck.pt"
    pol.save(str(p))
    back = load_policy(str(p), offline=True)
    assert back.rua_format == "points_3d_pmdist"
    assert torch.allclose(back.encode_vision(x5), v5, atol=1e-5)
