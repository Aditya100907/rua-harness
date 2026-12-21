import numpy as np

from scripts.r4_physical import fixture, knob, pick_place, wilson

PP = dict(closed=0.01, open=0.075, hold=10, lift_cm=3.0, place_cm=20.0, settle=0)
FX = dict(near_cm=8.0, travel_cm=10.0, win=16, settle_cm=0.5)
KN = dict(near_cm=5.0, win=16, settle_cm=0.5, dwell=16)


def _pp(grip_held: float):
    n = 200
    eef = np.zeros((n, 3))
    grip = np.full(n, 0.079)
    grip[50:120] = grip_held               # closed from 50 to 119, opens at 120
    eef[50:, 2] = np.linspace(0, 0.10, n - 50)   # the hand rises after the grasp
    return eef, grip


def test_pick_place_fires_on_held_object_and_not_on_empty_close():
    eef, grip = _pp(0.05)
    assert pick_place(eef, grip, np.array([0.0, 0.0, 0.0]), PP) == 120
    eef, grip = _pp(0.001)                 # closed on nothing
    assert pick_place(eef, grip, np.array([0.0, 0.0, 0.0]), PP) is None


def test_pick_place_needs_place_near_perceived_point():
    eef, grip = _pp(0.05)
    assert pick_place(eef, grip, np.array([1.0, 1.0, 0.0]), PP) is None


def test_fixture_needs_contact_travel_and_settle():
    n = 200
    eef = np.zeros((n, 3))
    eef[:, 0] = np.r_[np.linspace(0.3, 0.0, 50), np.linspace(0.0, -0.2, 50), np.full(100, -0.2)]
    t = fixture(eef, np.zeros(3), FX)
    assert t is not None and t >= 100
    assert fixture(eef, np.full(3, np.nan), FX) is None          # no perceived point -> never fires
    assert fixture(eef, np.array([5.0, 5.0, 5.0]), FX) is None   # never near it


def test_knob_dwell():
    n = 100
    eef = np.zeros((n, 3))
    eef[:30, 0] = np.linspace(0.2, 0.0, 30)
    t = knob(eef, np.zeros(3), KN)
    assert t is not None and t >= 30 + 16 - 1


def test_wilson():
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
