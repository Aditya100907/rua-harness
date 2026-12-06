import numpy as np

from policy.failures import classify


def _z(tmp_path, others):
    n = 20
    eef = np.tile([0.5, 0, 1.0], (n, 1)).astype(float)
    obj = np.tile([0.8, 0, 0.9], (n, 1)).astype(float)       # target never touched, never lifted
    p = tmp_path / "x.npz"
    np.savez(p, eef=eef, obj=obj, grip_cmd=np.ones(n), others=others)
    return np.load(p)


def test_wrong_object_when_a_distractor_is_lifted(tmp_path):
    o = np.tile([[0.5, 0.0, 0.95]], (20, 1, 1)).astype(float)
    o[10:, 0, 2] += 0.08
    assert classify(_z(tmp_path, o)) == "wrong_object"


def test_never_reached_when_nothing_moves(tmp_path):
    o = np.tile([[0.5, 0.0, 0.95]], (20, 1, 1)).astype(float)
    assert classify(_z(tmp_path, o)) == "never_reached"
