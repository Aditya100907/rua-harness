import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("r4", Path(__file__).parents[1] / "scripts" / "r4_signals.py")
r4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r4)


def test_stopped_moving_fires_after_still_window():
    eef = np.r_[np.linspace([0, 0, 0], [0.3, 0, 0], 50), np.tile([[0.3, 0, 0]], (40, 1))]
    grip = np.full(len(eef), 0.04)
    t = r4.stopped_moving(eef, grip, win=20, eef_cm=0.5, grip_cm=0.1)
    assert t is not None and 49 + 20 - 1 <= t <= 49 + 21


def test_stopped_moving_blocked_by_gripper_change():
    eef = np.zeros((60, 3))
    grip = np.linspace(0.08, 0.0, 60)          # closing the whole time: 0.13 cm per step
    assert r4.stopped_moving(eef, grip, win=20) is None


def test_min_t():
    eef = np.zeros((100, 3))
    grip = np.zeros(100)
    assert r4.stopped_moving(eef, grip, win=20, min_t=40) == 40


def test_score_false_and_missed():
    flag = np.r_[np.zeros(30, bool), np.ones(30, bool)]
    assert r4.score(flag, 10) == {"false_done": 1, "missed_done": 0, "flag_ever": 1}
    assert r4.score(flag, 35)["false_done"] == 0 and r4.score(flag, 35)["missed_done"] == 0
    assert r4.score(flag, None)["missed_done"] == 1
    assert r4.score(flag, 55)["missed_done"] == 1                 # flag held 20 steps by t=49, fired later
    assert r4.score(np.r_[np.zeros(50, bool), np.ones(10, bool)], None)["missed_done"] == 0   # flag held < 20


def test_step_type():
    assert r4.step_type("PickPlaceCounterToCabinet") == "pick-place"
    assert r4.step_type("OpenCabinet") == "fixture"
    assert r4.step_type("TurnOnSinkFaucet") == "knob/button"
