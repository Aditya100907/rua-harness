import numpy as np
import pytest

pytest.importorskip("torch")        # GitHub's unit job has no torch; runs locally and on Bouchet
from policy.pointer import items, lift_pm
from policy.libero.pointer_data import scene


def test_scene():
    assert scene("KITCHEN_SCENE10_put_the_butter_at_the_back") == "KITCHEN_SCENE10"
    assert scene("LIVING_ROOM_SCENE2_pick_up_the_milk") == "LIVING_ROOM_SCENE2"


def test_items_libero_two_cameras_and_place():
    s = {"task": "KITCHEN_SCENE3_put_the_moka_pot_on_the_stove", "has_place": True, "img": {"left": b"", "wrist": b""},
         "grasp_world": [0, 0, 0], "place_world": [0, 0, 0]}
    t = {"task": "KITCHEN_SCENE3_turn_on_the_stove", "has_place": False, "img": {"left": b"", "wrist": b""},
         "grasp_world": [0, 0, 0], "place_world": None}
    its = items([s, t])
    assert (0, "left", "place") in its and (0, "wrist", "grasp") in its
    assert not any(c == "right" for _, c, _ in its)
    assert not any(i == 1 and r == "place" for i, _, r in its)


def test_lift_pm_scales_256_to_map():
    pm = np.full((3, 128, 128), np.nan, np.float32)
    pm[:, 10, 20] = [1, 2, 3]
    assert np.allclose(lift_pm((41.0, 21.0), pm), [1, 2, 3])
    assert lift_pm((0.0, 0.0), pm) is None
