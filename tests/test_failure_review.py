import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import failure_review as F  # noqa: E402


def _ep(n=60, near_at=None, close_at=None, touch_at=None, lift=0.0, end_touch=False, far=0.3):
    g = np.zeros((n, 3)); t = np.zeros((n, 3)); t[:, 0] = far
    dist = np.full(n, 0.2)
    if near_at is not None:
        g[near_at:, 0] = far - 0.01; dist[near_at:] = 0.01
    grip = -np.ones(n); touch = np.zeros(n); two = np.zeros(n); dz = np.zeros(n)
    if close_at is not None:
        grip[close_at:] = 1
    if touch_at is not None:
        touch[touch_at:] = 1; two[touch_at:] = 1
        dz[touch_at + 5:touch_at + 15] = lift
    touch[-1] = float(end_touch)
    return dict(gpos=g, tpos=t, dist=dist, grip=grip, touch=touch, two=two, obj_dz=dz, jmove=np.zeros(n))


def test_closes_are_crossings():
    assert F.closes(np.array([-1, 1, 1, -1, 1])) == [1, 4]


def test_labels():
    lab = lambda **k: F.review(_ep(**k), False)["label"]  # noqa: E731
    assert lab() == "no_approach"
    assert lab(near_at=10) == "approach_no_close"
    assert lab(near_at=10, close_at=20) == "close_miss"
    assert lab(near_at=10, close_at=20, touch_at=22) == "grasp_no_lift"
    assert lab(near_at=10, close_at=20, touch_at=22, lift=0.05) == "lift_lost"
    assert lab(near_at=10, close_at=20, touch_at=22, lift=0.05, end_touch=True) == "held_not_placed"


def test_wrong_object_when_point_is_elsewhere():
    e = _ep(near_at=10, close_at=20, touch_at=22)
    e["tpos"][:, 0] = 2.0                      # pointed object far away; the original (dist) is reached
    assert F.review(e, True)["label"] == "wrong_object"
