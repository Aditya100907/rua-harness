import numpy as np

from policy.libero import prims


def test_segment_pick_place_cycle():
    n = 100
    actions = np.zeros((n, 7)); actions[:, 6] = -1
    actions[30:70, 6] = 1                         # close 30..69
    contact = np.zeros(n, bool); contact[28:72] = True
    fingers = np.zeros((n, 2)); fingers[30:70] = 0.01
    segs = prims.segment("carry", contact, actions, fingers)
    names = [s["name"] for s in segs]
    assert names == ["reach", "grasp", "carry", "release", "retreat"]
    assert segs[0]["start"] == 0 and segs[-1]["end"] == n
    assert all(a["end"] == b["start"] for a, b in zip(segs, segs[1:]))


def test_segment_no_grasp_push():
    n = 60
    actions = np.zeros((n, 7)); actions[:, 6] = -1
    contact = np.zeros(n, bool); contact[20:40] = True
    segs = prims.segment("push", contact, actions, np.zeros((n, 2)))
    assert [s["name"] for s in segs] == ["reach", "push", "retreat"]


def test_segment_no_contact_empty():
    assert prims.segment("carry", np.zeros(10, bool), np.zeros((10, 7)), np.zeros((10, 2))) == []


def test_command_text():
    assert prims.command_text({"pred": "turnon", "target": "flat_stove_1", "place": None}) == \
        "skill turn on object flat stove"
    assert prims.command_text({"pred": "close", "target": "white_cabinet_1_bottom_region", "place": None}) == \
        "skill close object white cabinet bottom"
    assert prims.command_text({"pred": "in", "target": "alphabet_soup_1", "place": "basket_1_contain_region"}) == \
        "skill pick place object alphabet soup to basket"
