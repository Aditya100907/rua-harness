"""Pick / place cut (policy/pickplace.py): the cut, the test-time hand-over, and the loop's re-query."""
import numpy as np

from policy import pickplace as pp


def _demo(n=100, close=30, lift=50):
    z = np.full(n, 1.0)
    z[lift:] = 1.0 + 0.01 * (np.arange(n - lift) + 1)          # 1 cm per frame from `lift`
    pos = np.stack([np.linspace(0, 1, n), np.zeros(n), z], 1)
    return np.arange(n) >= close, pos


def test_cut_at_three_cm_in_contact():
    c, pos = _demo()
    a, b = pp.cut(c, pos, [0.0, 0.0, 1.1], [1.0, 0.0, 1.5])
    assert (a["name"], a["start"], a["end"], b["name"], b["start"], b["end"]) == ("pick", 0, 52, "place", 52, 100)
    assert a["goal_world"] is None and b["goal_world"] == [1.0, 0.0, 1.5]
    assert np.allclose(b["target_world"], np.array([0, 0, 1.1]) + pos[52] - pos[0], atol=1e-5)
    c[:60] = False                                             # knocked up but not touched until frame 60
    assert pp.cut(c, pos, [0, 0, 1], [1, 0, 1])[0]["end"] == 60
    assert pp.cut(np.zeros(100, bool), pos, [0, 0, 1], [1, 0, 1]) is None


class _Policy:
    texts = []

    def set_instruction(self, t):
        self.texts.append(t)


def test_commander_hands_over_once(monkeypatch):
    import policy.prim_eval as pe

    class G:
        z, touch = 1.0, False

        def __init__(self, env, task):
            G.me = self

        def obj_pos(self):
            return np.array([0.0, 0.0, self.z])

        def touching(self):
            return self.touch
    monkeypatch.setattr(pe, "Grader", G)

    class R:
        pickplace, policy = True, _Policy()
        cmd = {"grasp_world": np.array([0, 0, 1.1]), "place_world": np.array([1.0, 0, 1.5]), "has": [True, True], "x": 1}
    r = R()
    assert pp.commander(None, r, "OpenDrawer") is None
    c = pp.commander(None, r, "PickPlaceSinkToCounter")
    assert r.cmd["has"] == [True, False] and r.cmd["x"] == 1 and r.policy.texts[-1] == "primitive: pick"
    G.me.z = 1.05
    assert not c.switched()                                    # up, but not held
    G.me.touch = True
    assert c.switched() and not c.switched()
    assert c.t_lift == 2 and r.cmd["has"] == [True, True] and r.policy.texts[-1] == "primitive: place"
    assert np.allclose(r.cmd["grasp_world"], [0, 0, 1.15]) and np.allclose(r.cmd["place_world"], [1.0, 0, 1.5])
    r.pickplace = False
    assert pp.commander(None, r, "PickPlaceSinkToCounter") is None


def test_run_episode_drops_the_chunk_on_replan():
    from policy.eval import run_episode

    class Env:
        def step(self, a):
            return {}, 0, False, {}

        def _check_success(self):
            return False
    asks, n = [], [0]

    def replan():
        n[0] += 1
        return n[0] == 3
    run_episode(Env(), "T", 0, lambda o, t: asks.append(t) or np.zeros((16, 12)), 20, reset_obs={}, replan=replan)
    assert asks == [0, 3, 11, 19]
