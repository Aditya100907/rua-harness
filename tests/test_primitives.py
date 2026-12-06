import numpy as np

from policy.primitives import _runs, segment


def _demo(n, close=None, open_=None, contact=()):
    a = np.zeros((n, 12)); a[:, 11] = -1
    if close is not None:
        a[close:open_ or n, 11] = 1
    st = np.zeros((n, 16)); st[:, 14:16] = 0.04
    if close is not None:
        st[close + 3:open_ or n, 14:16] = 0.01
    c = np.zeros(n, bool)
    for s, e in contact:
        c[s:e] = True
    return c, a, st


def test_runs_merges_short_gaps():
    b = np.zeros(30, bool); b[2:5] = True; b[7:9] = True; b[20:22] = True
    assert _runs(b) == [(2, 9), (20, 22)]


def test_pick_place_segments_cover_demo():
    c, a, st = _demo(200, close=60, open_=150, contact=[(58, 160)])
    segs = segment("PickPlaceCounterToCabinet", c, a, st)
    assert [s["name"] for s in segs] == ["reach", "grasp", "carry", "release", "retreat"]
    assert segs[0]["start"] == 0 and segs[-1]["end"] == 200
    assert all(x["end"] == y["start"] for x, y in zip(segs, segs[1:]))
    assert segs[0]["end"] == 58


def test_closed_finger_press_is_not_a_grasp():
    c, a, st = _demo(120, close=20, contact=[(80, 90)])
    segs = segment("TurnOnMicrowave", c, a, st)
    assert [s["name"] for s in segs] == ["reach", "push", "retreat"]
    assert segs[1]["start"] == 80 and segs[1]["end"] == 90


def test_no_contact_gives_no_segments():
    c, a, st = _demo(50)
    assert segment("OpenDrawer", c, a, st) == []


def test_two_grasp_cycles_double_door():
    c, a, st = _demo(300, close=50, open_=100, contact=[(48, 105), (180, 240)])
    a[180:230, 11] = 1
    st[183:230, 14:16] = 0.01
    segs = segment("OpenCabinet", c, a, st)
    assert [s["name"] for s in segs] == ["reach", "grasp", "pull", "release", "reach", "grasp", "pull", "release",
                                         "retreat"]
    assert all(x["end"] == y["start"] for x, y in zip(segs, segs[1:])) and segs[-1]["end"] == 300
