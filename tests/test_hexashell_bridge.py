"""run_skill inside HexaShell: the wire format, the policy service's obs rebuild, and the server-side loop
(policy/hexashell_tool/casa.py) on a fake CasaSim. No simulator, torch or HexaShell needed."""
import socket
import threading

import numpy as np
import pytest

from policy import sim as psim
from policy.hexashell_tool import casa, wire


def test_wire_roundtrip():
    a, b = socket.socketpair()
    msg = {"op": "act", "images": np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3),
           "state": np.linspace(0, 1, 16), "nested": {"x": [1, np.float32(2.5), None, "s"], "p": np.eye(3)}}
    wire.send(a, msg)
    out = wire.recv(b)
    assert out["op"] == "act"
    assert out["images"].dtype == np.uint8 and np.array_equal(out["images"], msg["images"])
    assert np.allclose(out["state"], msg["state"]) and np.allclose(out["nested"]["p"], np.eye(3))
    assert out["nested"]["x"] == [1, 2.5, None, "s"]
    a.close()
    with pytest.raises(wire.WireError):
        wire.recv(b)


def test_obs_from_rebuilds_state_and_images():
    from policy.hexashell_tool.service import obs_from
    st = np.arange(16, dtype=np.float64)
    imgs = np.random.default_rng(0).integers(0, 255, (2, 8, 8, 3), dtype=np.uint8)
    obs = obs_from(imgs, st, ["left", "wrist"])
    assert np.array_equal(psim.state16(obs), st)
    assert np.array_equal(psim.images(obs, ["left", "wrist"]), imgs)   # flipped back to dataset orientation


class _Env:
    def __init__(self):
        self.sim = self
        self.rendered = []

    def render(self, camera_name, width, height):
        self.rendered.append((camera_name, width))
        return np.zeros((height, width, 3), np.uint8)

    def _get_observations(self, force_update=False):
        return {k: np.zeros(n) for k, n in psim.STATE_KEYS}


class _Sim:
    task, size = "OpenDrawer", 512

    def __init__(self, horizon=750, succeed_at=None):
        self.env, self.horizon, self.steps, self.success = _Env(), horizon, 0, False
        self.succeed_at = succeed_at
        self.to_start = np.eye(4)
        self.to_start[:3, 3] = (-1.0, -2.0, 0.0)          # start frame = world shifted
        self.actions = []

    @property
    def over(self):
        return self.success or self.steps >= self.horizon

    def step(self, a):
        if self.over:
            return False
        self.actions.append(np.asarray(a))
        self.steps += 1
        if self.succeed_at is not None and self.steps >= self.succeed_at:
            self.success = True
        return not self.over


class _Client:
    def __init__(self, fmt="sentence", cams=("left", "wrist")):
        self.fmt, self.cams, self.calls = fmt, list(cams), []

    def info(self):
        return {"format": self.fmt, "cams": self.cams, "run_id": "r", "step": 1}

    def call(self, op, **args):
        self.calls.append((op, args))
        if op == "begin":
            return {"ok": True, "words": args.get("instruction") or "Open the drawer.", "format": self.fmt, "notes": []}
        assert args["images"].shape == (len(self.cams), 256, 256, 3) and args["state"].shape == (16,)
        chunk = np.zeros((16, 12))
        chunk[:, 11] = 1.0                                   # gripper_close in LeRobot order
        return {"ok": True, "chunk": chunk}


def test_loop_runs_to_max_seconds_in_chunks_of_8():
    s, c = _Sim(), _Client()
    out = casa.run_on_casa(s, skill="open", object="drawer", max_seconds=1.0, policy=c)
    assert out["steps"] == 20 and s.steps == 20 and out["reason"] == "max_seconds"
    assert [op for op, _ in c.calls].count("act") == 3          # 8 + 8 + 4
    assert np.allclose(s.actions[0], psim.lerobot_to_env_action(np.eye(1, 12, 11)[0]))   # env order, binarized
    assert out["grading_only"] == {"success": False}
    assert set(out["pictures"]) == {"left", "right"} and out["pictures"]["left"].shape == (512, 512, 3)
    assert ("robot0_eye_in_hand", 256) in s.env.rendered          # the policy's cameras at 256


def test_loop_stops_at_success_and_horizon():
    s = _Sim(succeed_at=13)
    out = casa.run_on_casa(s, skill="open", object="drawer", policy=_Client())
    assert out["steps"] == 13 and out["reason"] == "success_check" and out["grading_only"]["success"]
    s = _Sim(horizon=700)
    s.steps = 690
    out = casa.run_on_casa(s, skill="open", object="drawer", max_seconds=30, policy=_Client())
    assert out["steps"] == 10 and out["reason"] == "max_steps"
    assert any("10 steps left" in n for n in out["notes"])
    with pytest.raises(casa.SkillRefused):
        casa.run_on_casa(s, skill="open", object="drawer", policy=_Client())


def test_points_go_to_world_and_cap():
    s, c = _Sim(), _Client(fmt="points_3d_rgb")
    out = casa.run_on_casa(s, skill="open", object="drawer", object_xyz=(0.5, 0.0, 0.8), max_seconds=99, policy=c)
    begin = dict(c.calls[0][1])
    assert np.allclose(begin["grasp_world"], (1.5, 2.0, 0.8)) and begin["place_world"] is None
    assert out["max_seconds"] == 30.0 and any("at most 30" in n for n in out["notes"])
    for bad in (0, -1, "x"):
        with pytest.raises(casa.SkillRefused):
            casa.run_on_casa(_Sim(), skill="open", object="drawer", max_seconds=bad, policy=c)


def test_service_over_socket():
    """The real socket path: a stand-in service answering begin/act with the wire format."""
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix="rua", dir="/tmp")    # AF_UNIX paths are short (pytest's tmp_path is too long on macOS)
    path = d + "/p.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)

    def serve():
        conn, _ = srv.accept()
        with conn:
            while True:
                try:
                    m = wire.recv(conn)
                except wire.WireError:
                    return
                if m["op"] == "info":
                    r = {"ok": True, "format": "sentence", "cams": ["left", "right"]}
                elif m["op"] == "begin":
                    r = {"ok": False, "kind": "ValueError", "error": "run_skill: bad"} if m["skill"] == "fly" else \
                        {"ok": True, "words": "w", "format": "sentence", "notes": []}
                else:
                    r = {"ok": True, "chunk": np.zeros((16, 12), np.float32)}
                wire.send(conn, r)

    threading.Thread(target=serve, daemon=True).start()
    c = casa.PolicyClient(path, timeout_s=10)
    with pytest.raises(casa.SkillRefused) as e:
        casa.run_on_casa(_Sim(), skill="fly", object="x", policy=c)
    assert e.value.kind == "ValueError"
    out = casa.run_on_casa(_Sim(), skill="open", object="drawer", max_seconds=0.5, policy=c)
    assert out["steps"] == 10 and out["words"] == "w"
    c.close()
    srv.close()
    shutil.rmtree(d, ignore_errors=True)


def test_home_off_by_default_and_on_by_env(monkeypatch):
    monkeypatch.delenv("RUA_SKILL_HOME", raising=False)
    s = _Sim()
    out = casa.run_on_casa(s, skill="open", object="drawer", max_seconds=1.0, policy=_Client())
    assert s.steps == 20 and out["home"] is None and "home" not in out["policy"]

    class _EnvQ(_Env):
        def _get_observations(self, force_update=False):
            o = super()._get_observations(force_update)
            o["robot0_base_to_eef_quat"] = np.array([0.0, 0.0, 0.0, 1.0])
            return o
    monkeypatch.setenv("RUA_SKILL_HOME", "1")
    monkeypatch.setenv("RUA_SKILL_HOME_STEPS", "30")
    s = _Sim()
    s.env = _EnvQ()
    out = casa.run_on_casa(s, skill="open", object="drawer", max_seconds=1.0, policy=_Client())
    h = out["home"]
    assert h["home_move_steps"] == 30 and h["home_steps"] == 35 and out["policy"]["home"] == h   # the fake arm never moves
    assert out["steps"] == 20 and s.steps == 55
    a0 = psim.lerobot_to_env_action(np.r_[np.zeros(4), -1.0, np.zeros(7)])
    assert np.allclose(s.actions[0][7:], a0[7:]) and s.actions[0][6] == -1.0      # base still, arm mode, gripper open
    monkeypatch.setenv("RUA_SKILL_HOME", "start")   # only a call at step 0 homes
    s = _Sim()
    s.env = _EnvQ()
    out = casa.run_on_casa(s, skill="open", object="drawer", max_seconds=1.0, policy=_Client())
    assert out["home"]["home_steps"] == 35 and s.steps == 55
    out = casa.run_on_casa(s, skill="open", object="drawer", max_seconds=1.0, policy=_Client())
    assert out["home"] is None and s.steps == 75
