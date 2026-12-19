"""GR00T bridge: input layout, action order and signs, and the socket round trip (no GR00T needed)."""
import threading

import numpy as np
import pytest

from policy import groot


def fake_output(h=16):
    out = {f"action.{k}": np.full((1, h, e - s), 0.1 * s) for k, (s, e) in groot.ACTION.items()}
    out["action.gripper_close"] = (np.arange(h) % 2).astype(float)[None, :, None]
    out["action.control_mode"] = np.zeros((1, h, 1))
    return out


def test_build_obs_layout():
    im = np.zeros((3, 8, 8, 3), np.uint8)
    im[2] = 7
    o = groot.build_obs(im, ["left", "right", "wrist"], np.arange(16), "open the drawer")
    assert o["video.robot0_eye_in_hand"].shape == (1, 1, 8, 8, 3) and o["video.robot0_eye_in_hand"].max() == 7
    assert o["state.end_effector_rotation_relative"].tolist() == [[[10, 11, 12, 13]]]
    assert o["state.gripper_qpos"].tolist() == [[[14, 15]]]
    assert o["annotation.human.task_description"].tolist() == ["open the drawer"]


def test_parse_action_order_and_signs():
    from policy import sim
    a = groot.parse_action(fake_output())
    assert a.shape == (16, 12)
    assert np.allclose(a[:, 5:8], 0.5) and np.allclose(a[:, 8:11], 0.8)
    assert a[:4, 11].tolist() == [-1, 1, -1, 1] and set(a[:, 4]) == {-1}
    e = sim.lerobot_to_env_action(a)
    assert e[0, 6] == -1 and e[1, 6] == 1                      # gripper 0 -> open, 1 -> closed in the simulator


def test_actions_match_dataset_ranges():
    assert groot.ACTION == {k: tuple(v) for k, v in __import__("policy.sim", fromlist=["x"]).LEROBOT_ACTION.items()}


def test_round_trip_and_error(monkeypatch):
    from multiprocessing.connection import Listener
    from policy import sim
    monkeypatch.setenv("RUA_GROOT_KEY", "test")
    seen = []

    def predict(seed, obs):
        seen.append((seed, str(obs["annotation.human.task_description"][0])))
        if len(seen) == 3:
            raise ValueError("boom")
        return fake_output()
    li = Listener(("127.0.0.1", 0), authkey=b"test")
    threading.Thread(target=groot.serve_forever, args=(predict, li), daemon=True).start()
    r = groot.GrootRunner(f"127.0.0.1:{li.address[1]}")
    obs = {f"{n}_image": np.zeros((4, 4, 3), np.uint8) for n in sim.CAMERAS.values()}
    obs.update({k: np.zeros(n) for k, n in sim.STATE_KEYS})
    r.episode_seed = 1000
    r.set_task("OpenDrawer", "open it", cmd_opts={"drop": "", "twin": False, "point_error_cm": 0.0})
    assert r.act(obs).shape == (16, 12)
    r.act(obs)
    assert seen[0][0] != seen[1][0] and seen[0][1] == "open it"
    with pytest.raises(RuntimeError, match="boom"):
        r.act(obs)
    with pytest.raises(ValueError):
        r.set_task("OpenDrawer", "open it", cmd_opts={"drop": "all"})
    li.close()
