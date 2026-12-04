"""Receding horizon with bridging (eval --blend): which chunk steps run and how the overlap is cross-faded."""
import numpy as np

from policy import eval as E


class FakeEnv:
    def __init__(self):
        self.done = []

    def step(self, a):
        self.done.append(np.asarray(a).copy())
        return {}, 0, False, {}

    def _check_success(self):
        return False


def _run(monkeypatch, execute, blend, horizon):
    monkeypatch.setattr(E.sim, "lerobot_to_env_action", lambda a: np.asarray(a, float))
    env, calls = FakeEnv(), []

    def act(obs, t):          # chunk queried at step t: value 1000 * t + chunk index, in every dim
        calls.append(t)
        return np.tile((1000.0 * t + np.arange(16))[:, None], (1, 12))
    E.run_episode(env, "X", 0, act, horizon, execute=execute, blend=blend, reset_obs={})
    return calls, np.array([a[0] for a in env.done])


def test_no_blend_unchanged(monkeypatch):
    calls, a = _run(monkeypatch, 8, 0, 16)
    assert calls == [0, 8]
    assert a.tolist() == list(range(8)) + [8000 + k for k in range(8)]


def test_blend_8_4(monkeypatch):
    calls, a = _run(monkeypatch, 8, 4, 12)
    assert calls == [0, 4, 8]                           # a new chunk every execute - blend = 4 steps
    assert a[:4].tolist() == [0, 1, 2, 3]               # first chunk alone
    for k in range(4):                                  # steps 4-7: chunk@0 steps 4-7 fade into chunk@4 steps 0-3
        w = (k + 1) / 5
        assert np.isclose(a[4 + k], (1 - w) * (4 + k) + w * (4000 + k))
    for k in range(4):                                  # steps 8-11: chunk@4 steps 4-7 fade into chunk@8 steps 0-3
        w = (k + 1) / 5
        assert np.isclose(a[8 + k], (1 - w) * (4000 + 4 + k) + w * (8000 + k))
