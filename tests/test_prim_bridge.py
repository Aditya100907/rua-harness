"""LIBERO primitive eval --blend: bridging within a primitive and across the grasp-to-carry hand-off."""
import numpy as np

from policy.libero.prim_eval import bridge_chunk


def ch(v):
    return np.tile((v + np.arange(16.0))[:, None], (1, 7))


def test_off_is_plain_execute():
    assert bridge_chunk(ch(0), None, 8, 0)[:, 0].tolist() == list(range(8))


def test_within_primitive():
    b = {}
    r0 = bridge_chunk(ch(0), b, 8, 4)
    assert r0[:, 0].tolist() == [0, 1, 2, 3]
    b["since"] = 4                                       # 4 steps ran
    r1 = bridge_chunk(ch(1000), b, 8, 4)
    assert np.allclose(r1[:, 0], [(1 - (k + 1) / 5) * (4 + k) + (k + 1) / 5 * (1000 + k) for k in range(4)])


def test_handoff_mid_chunk():
    b = {}
    bridge_chunk(ch(0), b, 8, 4)                         # grasp chunk
    b["since"] = 2                                       # grasp done after 2 of its 4 steps
    r = bridge_chunk(ch(500), b, 8, 4)                   # carry's first chunk fades from grasp steps 2..5
    assert np.allclose(r[:, 0], [(1 - (k + 1) / 5) * (2 + k) + (k + 1) / 5 * (500 + k) for k in range(4)])
    assert b["since"] == 0 and b["prev"][0, 0] == 500


def test_log_actions_flags():
    """--log-actions: chunk_start on each new chunk, handoff only on the first step of a later primitive, raw_prev
    = the previous chunk's plan at the current step (across the hand-off)."""
    from policy.libero import prim_eval as PE

    class Runner:
        def __init__(self):
            self.n = 0

        def set_points(self, *a):
            pass

        def act(self, obs):
            self.n += 1
            return ch(100 * self.n)

    class G:
        probe = None
        run = 0

        def done(self, name, obs, cmd):
            return False

    class Env:
        def step(self, a):
            return {}, 0, False, {}

    r, alog, lg = Runner(), [], {}
    cmd = {"target": [0, 0, 0], "goal": None}
    PE.run_primitive(Env(), r, G(), "grasp", cmd, {}, 10, execute=8, alog=alog, lg=lg)
    PE.run_primitive(Env(), r, G(), "carry", cmd, {}, 4, execute=8, alog=alog, lg=lg)
    assert len(alog) == 14
    assert [x["chunk_start"] for x in alog] == [1] + [0] * 7 + [1, 0, 1, 0, 0, 0]
    assert [x["handoff"] for x in alog] == [0] * 10 + [1, 0, 0, 0]
    assert alog[0]["raw_prev"] is None
    assert alog[8]["raw_prev"][0] == 100 + 8 and alog[8]["raw_new"][0] == 200
    assert alog[10]["raw_prev"][0] == 200 + 2 and alog[10]["raw_new"][0] == 300   # grasp's chunk 2 ran 2 steps
