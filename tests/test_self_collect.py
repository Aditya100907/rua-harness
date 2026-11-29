"""Self-collected rollouts (policy/self_collect.py): saved successes -> virtual task -> RoboCasaDataset."""
import json

import numpy as np

from policy import paths


def _fake_raw(raw, task, n_eps=3):
    from policy.extract_frames import encode_jpeg
    from policy.self_collect import REC_CAMS, save_episode
    d = raw / task
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    eps = []
    for k in range(n_eps):
        n = 20 + 5 * k
        st = rng.normal(size=(n, 16))
        ac = rng.normal(size=(n, 12))
        imgs = {c: [np.full((256, 256, 3), (10 * k + t) % 250, np.uint8) for t in range(n)] for c in REC_CAMS}
        save_episode(d / f"seed{5000 + k:06d}.npz", st, ac, {c: [encode_jpeg(i) for i in v] for c, v in imgs.items()},
                     f"open the drawer {k % 2}", 5000 + k, task)
        eps.append((st, ac, imgs))
    return eps


def test_snap():
    from policy.self_collect import snap
    a = np.zeros((2, 12))
    a[:, 4], a[:, 11] = [0.3, -0.2], [-0.7, 0.1]
    s = snap(a)
    assert list(s[:, 4]) == [1, -1] and list(s[:, 11]) == [-1, 1]
    assert np.all(s[:, :4] == 0)


def test_paths():
    n = paths.self_task_name("OpenDrawer", "r1")
    assert paths.is_self_task(n) and paths.source_task(n) == "OpenDrawer"
    assert not paths.is_self_task("OpenDrawer")


def test_build_roundtrip(tmp_path, monkeypatch):
    from policy.data import Quantile, RoboCasaDataset
    from policy.self_collect import build
    monkeypatch.setenv("RUA_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("RUA_FRAMES", str(tmp_path / "frames"))
    eps = _fake_raw(tmp_path / "raw", "OpenDrawer")
    info = build(tmp_path / "raw", "OpenDrawer", "t", max_eps=2)
    assert info["episodes"] == 2 and info["frames"] == 20 + 25
    name = paths.self_task_name("OpenDrawer", "t")
    q = {"q01": [-3.0] * 16, "q99": [3.0] * 16}
    qa = {"q01": [-3.0] * 12, "q99": [3.0] * 12}
    stats = {"per_task": {name: {"state": q, "action": qa}}, "clip": 0.0,
             "zscore": {"state": {"mean": [0] * 16, "std": [1] * 16}, "action": {"mean": [0] * 12, "std": [1] * 12}}}
    ds = RoboCasaDataset([name], cams=("left", "wrist"), norm_stats=stats)
    assert len(ds) == 45
    s = ds[20 + 3]                                  # episode 1, frame 3
    assert s["episode"] == 1 and s["frame"] == 3 and s["text"] == "open the drawer 1"
    np.testing.assert_allclose(Quantile(q["q01"], q["q99"]).unnormalize(s["state"]), eps[1][0][3], atol=1e-5)
    np.testing.assert_allclose(Quantile(qa["q01"], qa["q99"]).unnormalize(s["actions"][0]), eps[1][1][3], atol=1e-5)
    assert s["images"].shape == (2, 256, 256, 3)
    assert abs(int(s["images"][0].mean()) - (10 + 3)) <= 2       # JPEG of a flat image
    meta = json.loads((paths.self_task_dir(name) / "meta" / "self_collect.json").read_text())
    assert meta["seeds"] == [5000, 5001]
