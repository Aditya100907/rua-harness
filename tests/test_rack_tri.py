import numpy as np

from policy.eval_pointer import triangulate


class V:
    def __init__(self, pos):
        T = np.eye(4)
        T[:3, 3] = pos
        self.T_world_cam = T
        self.K = np.array([[100.0, 0, 128], [0, 100.0, 128], [0, 0, 1]])


def _px(v, p):
    from simlib.camera import world_to_pixel
    uv, _ = world_to_pixel(p, v.K, v.T_world_cam)
    return {"u": float(uv[0]), "v": float(uv[1])}


def test_triangulate_recovers_point():
    v = {"left": V([-0.5, 0, 0]), "right": V([0.5, 0, 0])}
    p = np.array([0.1, 0.05, 2.0])
    pred = {c: _px(v[c], p) for c in v}
    t = triangulate(pred, v)
    assert t is not None and np.linalg.norm(t - p) < 1e-6


def test_triangulate_behind_is_none():
    v = {"left": V([-0.5, 0, 0]), "right": V([0.5, 0, 0])}
    pred = {"left": {"u": 56.0, "v": 128.0}, "right": {"u": 200.0, "v": 128.0}}    # rays diverge: meet behind
    assert triangulate(pred, v) is None
