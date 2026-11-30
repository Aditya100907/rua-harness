"""policy/seam_collect.py (seam homing data) and the --self-frac sampler weights (policy/data.py)."""
import numpy as np
import pytest

from policy import homing, seam_collect
from policy.data import RoboCasaDataset


def _stats():
    q01 = [0, 0, 0, 0, -1, -1, -0.8, -1, -0.2, -0.05, -0.24, -1]
    q99 = [0.4, 0, 0, 0, 1, 1, 0.76, 1, 0.2, 0.26, 0.24, 1]
    return {"per_task": {"T": {"action": {"q01": q01, "q99": q99}}}}


def test_arm_limits_include_zero_and_min_range():
    lo, hi = seam_collect.arm_limits(_stats(), "T")
    assert lo.shape == hi.shape == (6,)
    assert np.allclose(lo, [-1, -0.8, -1, -0.2, -0.1, -0.24])     # -0.05 widened to -0.1
    assert np.allclose(hi, [1, 0.76, 1, 0.2, 0.26, 0.24])


def test_home_action_clipped_and_moves_toward_pose():
    lo, hi = seam_collect.arm_limits(_stats(), "T")
    pose = {"pos": [0.5, 0.0, 0.8], "quat": [0.0, 0.0, 0.0, 1.0]}
    st = np.zeros(16)
    st[7:10] = [0.1, 0.3, 0.8]
    st[10:14] = [0.0, 0.0, np.sin(0.5), np.cos(0.5)]     # 1 rad about z off
    a = seam_collect.seam_home_action(st, pose, lo, hi)
    assert a[4] == homing.ARM_MODE and a[11] == homing.GRIP_OPEN and np.all(a[:4] == 0)
    assert np.all(a[5:11] >= lo - 1e-12) and np.all(a[5:11] <= hi + 1e-12)
    assert a[5] > 0 and a[6] < 0                          # toward +x, -y
    assert a[10] == pytest.approx(-0.24)                  # rotation back about z, clipped to q01
    assert not seam_collect.at_pose(st, pose)
    st[7:10], st[10:14] = pose["pos"], pose["quat"]
    assert seam_collect.at_pose(st, pose)


def test_protected_seeds_refused():
    seam_collect.check_seeds([6000, 6001])
    for s in (1000, 2050, 5003):
        with pytest.raises(SystemExit):
            seam_collect.check_seeds([6000, s])


def test_self_weights():
    ds = object.__new__(RoboCasaDataset)
    ds.tables = [{"task": "OpenDrawer"}, {"task": "OpenCabinet__self_seamhome"}]
    ds.index = np.array([[0, 0, i, i] for i in range(90)] + [[1, 0, i, i] for i in range(10)])
    w = ds.self_weights(0.25)
    assert w[:90].sum() == pytest.approx(0.75) and w[90:].sum() == pytest.approx(0.25)
    ds.tables = [{"task": "OpenDrawer"}, {"task": "OpenCabinet"}]
    assert np.all(ds.self_weights(0.25) == 1)
