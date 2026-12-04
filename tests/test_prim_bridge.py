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
