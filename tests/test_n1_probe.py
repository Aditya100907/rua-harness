import numpy as np

from policy import eval as ev


def test_predict_end_sums_the_executed_position_deltas_in_the_base_frame():
    o = {"robot0_base_pos": np.array([1.0, 2.0, 0.0]), "robot0_base_quat": np.array([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]),
         "robot0_base_to_eef_pos": np.array([0.5, 0.0, 1.0]), "robot0_base_to_eef_quat": np.array([0, 0, 0, 1.0]),
         "robot0_gripper_qpos": np.zeros(2)}
    ch = np.zeros((2, 16, 12))
    ch[1, :8, 5] = 1.0                       # +x in the base frame for the 8 executed steps
    ch[1, 8:, 5] = 5.0                       # not executed: ignored
    e = ev.n1_predict_end(o, ch, 8)
    # base yawed 90 deg: base +x is world +y
    assert np.allclose(e[0], [1.0, 2.5, 1.0]) and np.allclose(e[1], [1.0, 2.5 + 8 * ev.N1_STEP_M, 1.0])
