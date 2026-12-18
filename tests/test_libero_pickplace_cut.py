import numpy as np

from policy.libero import prims as P


def _trace(n=40, lift_at=25, touch_from=15):
    z = np.full(n, 0.90)
    z[lift_at:] = 0.90 + 0.04
    pos = np.stack([np.linspace(0, 0.3, n), np.zeros(n), z], 1)
    touch = np.zeros(n, bool)
    touch[touch_from:] = True
    return {"target_pos": pos, "contact_target": touch, "place_pos": np.array([0.5, 0.1, 0.95]), "n": n,
            "base_pos": np.zeros(3), "base_rot": np.eye(3)}


def test_cut_at_lift_in_contact():
    segs = P.cut_pick_place("carry", _trace())
    assert [s["name"] for s in segs] == ["pick", "place"]
    assert segs[0]["start"] == 0 and segs[0]["end"] == 25 and segs[1]["start"] == 25 and segs[1]["end"] == 40
    assert segs[0]["goal"] is None and segs[1]["goal"] is not None


def test_lift_without_contact_does_not_count():
    tr = _trace(touch_from=30)          # object up at 25, touched only from 30
    assert P.lift_frame(tr) == 30


def test_no_lift_and_fixture_tasks():
    tr = _trace()
    tr["target_pos"][:, 2] = 0.90
    assert P.cut_pick_place("carry", tr) is None
    segs = P.cut_pick_place("turn", tr)
    assert len(segs) == 1 and segs[0]["name"] == "turn" and (segs[0]["start"], segs[0]["end"]) == (0, 40)
