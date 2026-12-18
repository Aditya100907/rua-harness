import numpy as np

from policy import eval as E


class FakeEnv:
    def __init__(self, succ_at):
        self.t, self.succ_at = 0, succ_at

    def reset(self):
        self.t = 0
        return {}

    def step(self, a):
        self.t += 1
        return {}, 0, False, {}

    def _check_success(self):
        return self.t >= self.succ_at


def _run(post, succ_at=10, horizon=40):
    env, seen = FakeEnv(succ_at), []
    act = lambda o, t: np.zeros((16, 12))     # noqa: E731
    r = E.run_episode(env, "X", 0, act, horizon, reset_obs={}, on_step=lambda o: seen.append(env.t),
                      post_success=post)
    return r, seen


def test_no_post_success_unchanged():
    r, seen = _run(0)
    assert r["success"] == 1 and r["steps"] == 10 and len(seen) == 10


def test_post_success_keeps_acting_but_reports_first_success():
    r, seen = _run(8)
    assert r["success"] == 1 and r["steps"] == 10 and len(seen) == 18


def test_failure_unchanged_by_post_success():
    r, seen = _run(8, succ_at=999)
    assert r["success"] == 0 and r["steps"] == 40 and len(seen) == 40
