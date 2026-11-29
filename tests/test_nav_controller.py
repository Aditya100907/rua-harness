"""Classical base controller (policy/nav_controller.py): geometry and command signs, no simulator."""
import numpy as np
import pytest

pytest.importorskip("scipy")


def _state(x, y, yaw, grip=0.04):
    s = np.zeros(16)
    s[0:2], s[3:7] = [x, y], [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)]
    s[14], s[15] = grip / 2, -grip / 2
    return s


def test_standoff_pose_faces_target():
    from policy.nav_controller import standoff_pose
    g = standoff_pose([2.0, 0.0, 0.9], [0.0, 0.0], standoff=0.5)
    assert np.allclose(g, [1.5, 0.0, 0.0])
    g = standoff_pose([0.0, 0.0, 0.9], [5.0, 5.0], standoff=0.5, approach_yaw=np.pi / 2)
    assert np.allclose(g, [0.0, -0.5, np.pi / 2])


def test_base_command_signs_and_gripper():
    from policy.nav_controller import base_command, holding
    a = base_command(_state(0, 0, np.pi / 2), [0.0, 1.0, np.pi])   # goal straight ahead, turn left
    assert a[0] > 0.5 and abs(a[1]) < 1e-6 and a[2] > 0 and a[4] == 1.0 and a[11] == -1.0
    assert np.hypot(a[0], a[1]) <= 1.0 + 1e-9
    assert holding(_state(0, 0, 0, grip=0.019)) and not holding(_state(0, 0, 0, grip=0.041))
