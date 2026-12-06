import json

import numpy as np

from policy import ladder_home


def test_sentence_side():
    assert ladder_home.sentence_side("Open the left drawer.") == "left"
    assert ladder_home.sentence_side("Open the right drawer.") == "right"
    assert ladder_home.sentence_side("Open the cabinet doors.") is None
    assert ladder_home.sentence_side("Move from the left to the right.") is None
    assert ladder_home.sentence_side("") is None


def test_side_clusters_use_side_word_and_drop_mismatches():
    xs = np.array([[0.6, 0.45, -1.57], [0.62, 0.43, -1.57], [0.6, -0.46, -1.57], [0.58, -0.44, -1.57],
                   [0.57, -0.58, -1.57]])
    sides = ["left", "left", "right", "right", "left"]      # the last: side word disagrees with the sign of y
    cl = {c["side"]: c for c in ladder_home.side_clusters(xs, sides)}
    assert cl["left"]["n"] == 2 and cl["right"]["n"] == 2
    assert cl["left"]["y"] > 0.4 and cl["right"]["y"] < -0.4
    # no side words: split by sign of y
    cl2 = ladder_home.side_clusters(xs[:4], ["", "", "", ""])
    assert sorted(c["side"] for c in cl2) == ["left_of_robot", "right_of_robot"]


class _Fx:
    pos = np.array([1.0, 0.0, 0.5])
    rot = 0.0


def test_choose_offset_side(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"fixture_offsets": {"OpenDrawer": {"clusters": [
        {"side": "left", "x": 0.6, "y": 0.45, "yaw_rel": -1.5708},
        {"side": "right", "x": 0.6, "y": -0.45, "yaw_rel": -1.5708}]}}}))
    obs = {"robot0_base_pos": np.array([0.0, 0.0, 0.0])}
    off_l, g_l = ladder_home.choose_offset("OpenDrawer", obs, _Fx(), file=f, side="left")
    off_r, g_r = ladder_home.choose_offset("OpenDrawer", obs, _Fx(), file=f, side="right")
    assert off_l["side"] == "left" and off_r["side"] == "right"
    # the goal puts the fixture at the cluster's offset in the goal's robot frame
    for off, g in ((off_l, g_l), (off_r, g_r)):
        c, s = np.cos(-g[2]), np.sin(-g[2])
        d = _Fx.pos[:2] - g[:2]
        assert np.allclose([c * d[0] - s * d[1], s * d[0] + c * d[1]], [off["x"], off["y"]], atol=1e-6)
