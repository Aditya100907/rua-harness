"""Real-arm demos (policy/realarm.py): a made-up scene with known geometry goes through the converter and the training
datasets; targets, depth, state and actions must come back where the scene put them."""
import json
import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from policy import realarm as ra

H, W, T = 480, 640, 20
K = np.array([[610.0, 0, 322.3], [0, 608.0, 238.6], [0, 0, 1]])      # RealSense convention
START = np.array([0.3, 0.0, 0.4])
GRASP, PLACE = np.array([0.55, 0.10, 0.02]), np.array([0.45, -0.12, 0.02])


def look_down(x, y, z, yaw=0.0):
    M = np.eye(4)
    M[:3, :3] = (R.from_euler("z", yaw) * R.from_euler("x", 180, degrees=True) * R.from_euler("x", 12, degrees=True)).as_matrix()
    M[:3, 3] = [x, y, z]
    return M


def table_depth(M, z=0.02):
    """uint16 mm of the plane at height z (base frame), seen from camera pose M."""
    v, u = np.mgrid[0:H, 0:W].astype(float)
    r = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ M[:3, :3].T
    return np.round((z - M[2, 3]) / r[..., 2] * 1000).astype(np.uint16)


def pixel(p, M):
    c = M[:3, :3].T @ (p - M[:3, 3])
    return float(K[0, 0] * c[0] / c[2] + K[0, 2]), float(K[1, 1] * c[1] / c[2] + K[1, 2])


def write_raw(root, task, n=3, place=False, clock=True, **over):
    for k in range(n):
        d = root / task / f"ep_{k:03d}"
        d.mkdir(parents=True)
        left = look_down(0.5, 0.0, 0.9)
        wrist = np.stack([look_down(0.5 + 0.002 * t, 0.02 * k, 0.6, 0.01 * t) for t in range(T)])
        a = np.linspace(0, 1, T)[:, None]
        a = a * a * (3 - 2 * a)                                # speeds up, slows down; a side swing differs per episode
        eef = START * (1 - a) + GRASP * a + np.array([0, 0.03 * (1 + k % 3), 0]) * np.sin(np.pi * a)
        low = dict(eef_pos=eef, eef_quat=np.tile(R.from_euler("x", 180, degrees=True).as_quat(), (T, 1)),
                   gripper_open=np.linspace(1, 0, T), act_pos=np.gradient(eef, axis=0), act_rot=0.01 * np.sin(np.arange(T))[:, None] * np.array([1, 2, 3]),
                   act_close=(np.arange(T) > 15).astype(float), K_left=K, K_wrist=K, T_base_cam_left=left, T_base_cam_wrist=wrist)
        low.update(over.get("low", {}))
        np.savez(d / "lowdim.npz", **low)
        info = {"sentence": "Pick up the mug and place it in the bin." if place else "Open the drawer.",
                "skill": "pick_place" if place else "open", "object": "mug" if place else "drawer", "target": "bin" if place else None,
                "source": "table" if place else None, "layout": k // 2,
                "clicks": {"grasp": ["left", *pixel(GRASP, left)], "place": ["left", *pixel(PLACE, left)] if place else None}}
        info.update(over.get("info", {}))
        (d / "episode.json").write_text(json.dumps(info))
        for c, P in (("left", np.broadcast_to(left, (T, 4, 4))), ("wrist", wrist)):
            rgb = np.zeros((T, H, W, 3), np.uint8)
            rgb[..., 0] = 200 if c == "left" else 30
            rgb[..., 2] = (np.arange(T) * 10 * clock)[:, None, None]      # clock: frames can be told apart by colour
            ra.write_mp4(d / f"{c}.mp4", rgb)
            mm = np.stack([table_depth(M) for M in P])
            mm[:, :5] = 0                                      # a band without readings
            np.savez(d / f"depth_{c}.npz", mm=over.get("mm", lambda x: x)(mm))


@pytest.fixture(scope="module")
def conv(tmp_path_factory):
    keep = {k: os.environ.get(k) for k in ("RUA_DATA", "RUA_FRAMES", "RUA_DEPTH")}
    raw, out = tmp_path_factory.mktemp("raw"), tmp_path_factory.mktemp("out")
    write_raw(raw, "RealOpenDrawer")
    write_raw(raw, "RealMugToBin", place=True)
    for t in ("RealOpenDrawer", "RealMugToBin"):
        ra.convert_task(raw, out, t)
    os.environ.update(RUA_DATA=str(out), RUA_FRAMES=str(out / "frames"), RUA_DEPTH=str(out / "depth"))
    yield out
    for k, v in keep.items():
        os.environ.pop(k, None) if v is None else os.environ.update({k: v})


def test_targets_land_where_the_scene_put_them(conv):
    from policy.label_commands import load_labels
    a, b = load_labels("RealOpenDrawer", conv / "labels")[1], load_labels("RealMugToBin", conv / "labels")[2]
    assert np.allclose(a["grasp_world"], GRASP, atol=0.002) and a["place_world"] is None
    assert np.allclose(b["grasp_world"], GRASP, atol=0.002) and np.allclose(b["place_world"], PLACE, atol=0.002)
    assert a["kv_text"] == "skill open object drawer" and b["kv_text"] == "skill pick place object mug from table to bin"


def test_point_maps_lie_on_the_table_in_both_cameras(conv):
    from policy.rerender import PointMapStore
    for c in ra.CAMS:
        for t in (0, 9, T - 1):
            pm = PointMapStore().point_map("RealMugToBin", 1, t, cam=c, frame="base")
            assert np.isnan(pm[:, 0]).all()                                # no reading stays no reading
            assert np.nanmax(np.abs(pm[2] - 0.02)) < 0.002


def test_half_pixel_and_crop(conv):
    """The point map's x, y (not only the height) agree with the raw camera model: a half-pixel slip would show."""
    from policy.rerender import PointMapStore
    pm = PointMapStore().point_map("RealOpenDrawer", 0, 0, cam="left", frame="base")
    M, k2, err = look_down(0.5, 0.0, 0.9), ra.crop_K(K, H, W), []
    for i, j in ((60, 40), (128, 200), (240, 128)):
        p = pm[:, i, j]
        c = M[:3, :3].T @ (p - M[:3, 3])
        u, v = k2[0, 0] * c[0] / c[2] + k2[0, 2], k2[1, 1] * c[1] / c[2] + k2[1, 2]
        assert abs(u - j - 0.5) < 0.02 and abs(v - i - 0.5) < 0.02
        ru, rv = pixel(p, M)                                              # back to the raw image, RealSense pixels
        err.append((ru - (80 + (j + 0.5) * 480 / 256 - 0.5), rv - ((i + 0.5) * 480 / 256 - 0.5)))
    assert np.abs(err).max() < 0.05


def test_state_and_action_layout(conv):
    from policy.data import load_task_table
    from policy.sim import lerobot_to_env_action
    tb = load_task_table("RealOpenDrawer")
    s, a = tb["states"][:T], tb["actions"][:T]
    assert np.allclose(s[:, :7], [0, 0, 0, 0, 0, 0, 1]) and np.allclose(s[-1, 7:10], GRASP)
    assert np.allclose(s[0, 14:], [0.04, -0.04]) and np.allclose(s[-1, 14:], 0)
    assert np.allclose(a[:, :5], [0, 0, 0, 0, -1]) and np.allclose(a[:, 9], 0.04 * np.sin(np.arange(T)))
    assert np.allclose(a[:, 5:8] * ra.POS_UNIT_M, np.gradient(s[:, 7:10], axis=0)) and np.ptp(a[:, 5:8], 0).min() > 0.1
    assert (a[:16, 11] == -1).all() and (a[16:, 11] == 1).all()
    assert lerobot_to_env_action(a)[16, 6] == 1


def test_training_samples(conv):
    from policy.data import RoboCasaDataset
    from policy.variants import CommandDataset
    ds = RoboCasaDataset(["RealOpenDrawer", "RealMugToBin"], cams=ra.CAMS)
    x = ds[5]
    assert x["images"].shape == (2, 256, 256, 3) and x["text"] == "Open the drawer."
    assert x["images"][0, ..., 0].mean() > 150 > x["images"][1, ..., 0].mean()      # left first, wrist second
    d = CommandDataset(ds, "points_3d_dist", labels_dir=conv / "labels", point_noise_cm=0)
    im = d[0]["images"][0]                                                          # left, grasp-distance channel
    i, j = np.unravel_index(im[..., 0].argmax(), im.shape[:2])
    u, v = pixel(GRASP, look_down(0.5, 0.0, 0.9))
    assert abs((u + 0.5 - 80) * 256 / 480 - j - 0.5) <= 3 and abs((v + 0.5) * 256 / 480 - i - 0.5) <= 3
    assert im[..., 1].max() == 0 and d[3 * T]["images"][0][..., 1].max() > 200       # place channel only when there is one


def test_check_reads_it_back(conv):
    r = ra.check_task(conv, "RealMugToBin")
    assert r["clicks"] == 6 and r["clicks_outside_crop"] == 0 and r["click_err_cm_max"] < 0.5
    assert r["gripper_to_grasp_target_cm_max"] < 0.5 and r["depth_valid_min"] > 0.9


@pytest.mark.parametrize("over, msg", [
    (dict(low={"act_pos": np.full((T, 3), 5.0)}), "controller units"),                       # millimetres, not metres
    (dict(low={"eef_quat": np.full((T, 4), 1.0)}), "not normalized"),
    (dict(low={"T_base_cam_left": np.diag([1.0, 1, 1, 2])}), "rigid"),
    (dict(mm=lambda m: m.astype(np.float32) / 1000), "uint16"),
    (dict(mm=lambda m: m[:-1]), "frames"),
    (dict(mm=lambda m: m * 0), "depth readings"),
    (dict(info={"clicks": {"grasp": None, "place": None}}), "grasp click")])
def test_bad_recordings_stop(tmp_path, over, msg):
    write_raw(tmp_path / "raw", "RealOpenDrawer", n=1, **over)
    with pytest.raises(ValueError, match=msg):
        ra.convert_task(tmp_path / "raw", tmp_path / "out", "RealOpenDrawer")


def test_split_keeps_layouts_together_and_feeds_training(tmp_path, monkeypatch):
    write_raw(tmp_path / "raw", "RealOpenDrawer", n=8)                  # layouts 0 0 1 1 2 2 3 3
    out = tmp_path / "out"
    ra.convert_task(tmp_path / "raw", out, "RealOpenDrawer")
    r = ra.split(out, ["RealOpenDrawer"], held=3)
    h = r["held"]["RealOpenDrawer"]
    assert len(h) == 4 and all((e ^ 1) in h for e in h)                  # both demos of a layout, or neither
    tr = json.loads((out / "splits" / "train.json").read_text())
    assert sorted(tr["RealOpenDrawer"] + h) == list(range(8))
    with pytest.raises(FileExistsError):
        ra.split(out, ["RealOpenDrawer"])
    monkeypatch.setenv("RUA_DATA", str(out))
    monkeypatch.setenv("RUA_FRAMES", str(out / "frames"))
    from policy import train
    from policy.data import RoboCasaDataset, load_task_table
    st = train.add_new_task_stats({"per_task": {}, "zscore": {}, "clip": 0.0}, ["RealOpenDrawer"], tr)   # with --episodes-json
    tb = load_task_table("RealOpenDrawer")
    rows = np.concatenate([np.arange(e * T, e * T + T) for e in tr["RealOpenDrawer"]])
    assert np.allclose(st["per_task"]["RealOpenDrawer"]["action"]["q99"], np.quantile(tb["actions"][rows], 0.99, 0))
    ds = RoboCasaDataset(["RealOpenDrawer"], cams=ra.CAMS, episodes=tr)
    assert set(ds.index[:, 1]) == set(tr["RealOpenDrawer"])


def test_group_errors_units():
    t = np.zeros((2, 16, 12))
    p = t.copy()
    p[..., 5] = 0.2                    # 0.2 units = 1 cm
    p[..., 9] = np.deg2rad(3) / 0.5
    t[..., 11] = 1
    p[..., 11] = np.where(np.arange(16) < 2, -1, 1)
    p[:, 8:] = 99                      # after the 8 executed steps: ignored
    e = ra.group_errors(p, t)
    assert np.isclose(e["pos_err_cm"], 1) and np.isclose(e["rot_err_deg"], 3) and np.isclose(e["gripper_right"], 0.75)


def test_openloop_refuses_a_leaky_or_missing_split(tmp_path):
    out, run = tmp_path / "out", tmp_path / "run"
    (out / "splits").mkdir(parents=True)
    run.mkdir()
    (out / "splits" / "held.json").write_text(json.dumps({"A": [1, 2]}))
    (tmp_path / "tr.json").write_text(json.dumps({"A": [0, 2]}))
    cfg = {"objective": "mse", "tasks": ["A"], "cams": ["left", "wrist"], "format": "sentence", "episodes_json": None}
    for ej, msg in ((None, "no demo is held out"), (str(tmp_path / "tr.json"), "in training and held out")):
        (run / "config.json").write_text(json.dumps({**cfg, "episodes_json": ej}))
        with pytest.raises(ValueError, match=msg):
            ra.openloop(out, run, "cpu")
