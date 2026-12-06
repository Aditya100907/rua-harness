import json

import numpy as np

from policy import handoff, homing


def _rotvec_to_quat(v):
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([0, 0, 0, 1.0])
    return np.concatenate([np.sin(a / 2) * v / a, [np.cos(a / 2)]])


def test_quat_roundtrip():
    v = np.array([0.3, -0.2, 0.5])
    assert np.allclose(homing.quat_to_rotvec(_rotvec_to_quat(v)), v)
    q = _rotvec_to_quat(v)
    assert np.allclose(homing.quat_to_rotvec(homing.quat_mul(q, homing.quat_inv(q))), 0)
    assert np.allclose(homing.quat_to_rotvec(-q), v)          # sign-free


def test_quat_mean_sign_flips():
    q = _rotvec_to_quat([0.1, 0.2, -0.3])
    qs = np.stack([q, -q, q, -q])
    m = homing.quat_mean(qs)
    assert abs(abs(np.dot(m, q)) - 1) < 1e-9


def test_frame0_pose_and_home_pose(tmp_path):
    q = _rotvec_to_quat([0.0, 3.0, 0.0])
    s = np.zeros((5, 16))
    s[:, 7:10] = [0.25, 0.0, 0.6]
    s[0, 7] = 0.30
    s[:, 10:14] = q
    s[1, 10:14] = -q
    p = homing.frame0_pose(s)
    assert np.allclose(p["pos"], [0.25, 0.0, 0.6]) and p["n"] == 5
    assert abs(abs(np.dot(p["quat"], q)) - 1) < 1e-4
    f = tmp_path / "h.json"
    f.write_text(json.dumps({"OpenDrawer": p, "default": p}))
    assert homing.home_pose("OpenDrawer", f)["task"] == "OpenDrawer"
    assert homing.home_pose("Unknown", f)["task"] == "default"


def test_drive_home_on_ideal_arm():
    """An arm that moves exactly by the commanded deltas reaches home and reports the cost."""
    st = np.zeros(16)
    st[7:10] = [0.55, 0.2, 0.9]
    st[10:14] = _rotvec_to_quat([0.0, 0.0, 1.2])
    st[14:16] = [0.021, -0.021]
    home = {"pos": [0.25, 0.0, 0.6], "quat": _rotvec_to_quat([0.0, 0.0, 0.0]).tolist(), "task": "t"}
    log = []

    def step(a):
        log.append(a.copy())
        st[7:10] += a[5:8] * homing.POS_SCALE
        dq = _rotvec_to_quat(a[8:11] * homing.ROT_SCALE)
        st[10:14] = homing.quat_mul(dq, st[10:14])
        return True
    r = homing.drive_home(step, lambda: st.copy(), home, grip="keep", max_steps=100, settle=3)
    assert r["home_err_cm"] < 1.0 and r["home_err_deg"] < 3.0
    assert r["home_steps"] == r["home_move_steps"] + 3 and r["home_move_steps"] < 30
    assert r["home_grip"] == homing.GRIP_OPEN                 # fingers 4.2 cm apart: open
    assert all(a[4] == homing.ARM_MODE and not a[0:4].any() for a in log)


def test_drive_home_stops_when_episode_over():
    st = np.zeros(16)
    st[10:14] = [0, 0, 0, 1.0]
    n = []

    def step(a):
        n.append(1)
        return len(n) < 4
    r = homing.drive_home(step, lambda: st.copy(), {"pos": [1.0, 0, 0], "quat": [0, 0, 0, 1.0]}, max_steps=50)
    assert r["home_steps"] == 4 and not r["home_alive"]


def test_parse_home_condition():
    assert handoff.parse_condition("pert0_home") == ("pert", 0.0)
    assert handoff.parse_condition("agent_home") == ("agent", 0.0)
    assert handoff.parse_condition("start_home") == ("mid", 0.0)


def test_home_file_has_default():
    d = json.loads(homing.HOME_FILE.read_text())
    assert "default" in d and len(d["default"]["pos"]) == 3 and len(d["default"]["quat"]) == 4
