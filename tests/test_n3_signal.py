import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import n3_signal as N  # noqa: E402


def test_fires_needs_three_steps_under_half_a_cm():
    assert N.fires(np.array([np.nan, 0.4, 0.4, 0.6, 0.4, 0.4, 0.4])).tolist() == [False] * 6 + [True]


def test_empty_close_and_held_close():
    n = 12
    grip = np.r_[-np.ones(2), np.ones(10)]
    empty = dict(touch=np.zeros(n), obj_dz=np.zeros(n), grip=grip, opening=np.r_[np.full(2, np.nan), np.full(10, 0.1)])
    e = N.episode(empty)
    assert e["fire"] == 1 and e["fire_empty"] == 1 and e["held_periods"] == 0
    held = dict(touch=np.r_[np.zeros(2), np.ones(10)], obj_dz=np.r_[np.zeros(2), np.full(10, 0.05)], grip=grip,
                opening=np.r_[np.full(2, np.nan), np.full(10, 2.0)])
    h = N.episode(held)
    assert h["fire"] == 0 and h["held_periods"] == 1 and h["held_false"] == 0
    held["opening"] = np.r_[np.full(2, np.nan), np.full(10, 0.2)]          # fires while the object is up: false fire
    h = N.episode(held)
    assert h["held_false"] == 1 and h["fire_empty"] == 0
