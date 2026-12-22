"""policy/libero/vla.py client-side conventions (research 429 wiring list, file 409)."""
import numpy as np

from policy.libero import vla


def test_quat2axisangle_matches_robosuite():
    from robosuite.utils import transform_utils as T
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q *= np.sign(q[3])     # robosuite's formula assumes w >= 0 for the shortest rotation; both use it as given
        assert np.allclose(vla.quat2axisangle(q), T.quat2axisangle(q.copy()), atol=1e-6)
    assert np.allclose(vla.quat2axisangle([0, 0, 0, 1.0]), 0)


def test_state_layout():
    obs = {"robot0_eef_pos": [0.1, 0.2, 0.3], "robot0_eef_quat": [0, 0, 0, 1.0], "robot0_gripper_qpos": [0.04, -0.04]}
    s = vla.vla_state(obs)
    assert s.dtype == np.float32 and s.shape == (8,)
    assert np.allclose(s, [0.1, 0.2, 0.3, 0, 0, 0, 0.04, -0.04])


def test_images_rotated_180():
    im = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    a, w = vla.vla_images({"agentview_image": im, "robot0_eye_in_hand_image": im})
    assert np.array_equal(a, im[::-1, ::-1]) and np.array_equal(w, np.rot90(im, 2))
    assert a.flags["C_CONTIGUOUS"]


def test_groot_gripper_open_close():
    # GR00T LIBERO: 1 = open, 0 = close; env: -1 open, +1 close
    assert np.array_equal(vla.groot_gripper([1.0, 0.9, 0.1, 0.0]), [-1, -1, 1, 1])


def test_execute_defaults():
    assert vla.EXECUTE == {"pi05": 10, "groot17": 8}
