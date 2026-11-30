import json

import numpy as np
import pytest

from policy import base_seen, ladder


def test_plane_normal_recovers_vertical_front_and_rejects_floor():
    rng = np.random.default_rng(1)
    yaw = np.radians(30)
    n_true = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    t = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    a, b = rng.uniform(-0.2, 0.2, 300), rng.uniform(-0.2, 0.2, 300)
    pts = np.array([1.0, 2.0, 0.8]) + a[:, None] * t + b[:, None] * np.array([0, 0, 1.0])
    pts += rng.normal(0, 0.002, pts.shape)
    pts[:40] += 0.05 * n_true                  # the handle sticks out of the front
    n, frac = base_seen.plane_normal(pts, rng)
    assert n is not None and abs(abs(n @ n_true) - 1) < 1e-3 and frac > 0.8
    psi = base_seen.facing_yaw(n, pts.mean(0), np.array([1.0, 2.0, 0.8]) + 2 * n_true)
    assert abs(base_seen.wrap(psi - yaw)) < 0.01           # oriented toward the viewer
    floor = np.c_[rng.uniform(0, 1, (200, 2)), np.zeros(200)]
    assert base_seen.plane_normal(floor, rng)[0] is None    # horizontal planes are not fixture fronts


def test_plane_normal_skips_edge_on_planes():
    rng = np.random.default_rng(2)
    a, b = rng.uniform(-0.2, 0.2, 300), rng.uniform(-0.2, 0.2, 300)
    side = np.c_[np.zeros(300), a, b]                         # plane x = 0, normal +-x
    assert base_seen.plane_normal(side, rng, view=[1.0, 0.0, 0.0])[0] is not None    # seen face-on
    assert base_seen.plane_normal(side, rng, view=[0.0, 1.0, 0.0])[0] is None        # seen edge-on


def test_front_plane_prefers_face_on_over_larger_side_panel():
    rng = np.random.default_rng(3)
    p = np.array([0.0, 0.0, 1.0])
    a, b = rng.uniform(-0.15, 0.15, 400), rng.uniform(-0.15, 0.15, 400)
    front = np.c_[np.full(150, -0.03), a[:150], b[:150]] + p          # front x = -0.03, normal -x
    side = np.c_[a[150:] - 0.1, np.full(250, 0.08), b[150:]] + p      # side panel y = 0.08, more points
    viewers = [np.array([-0.6, -0.5, 1.2]), np.array([-0.6, 0.5, 1.2])]
    n, frac = base_seen.front_plane(np.r_[front, side], p, viewers, rng)
    assert n is not None and abs(n[0]) > 0.99
    assert abs(base_seen.wrap(base_seen.facing_yaw(n, p, np.mean(viewers, 0)) - np.pi)) < 0.02


def test_goal_puts_seen_point_at_its_offset():
    off = {"x": 0.63, "y": 0.47, "psi_rel": -np.pi / 2 + 0.1}
    p, psi = np.array([2.0, -1.0]), 1.2
    g = base_seen.goal_from(p, psi, off)
    x, y, pr = base_seen.seen_offset(g[:2], g[2], p, psi)
    assert np.allclose([x, y, pr], [off["x"], off["y"], off["psi_rel"]], atol=1e-9)


def test_choose_takes_nearer_cluster_and_goal_error(tmp_path):
    f = tmp_path / "o.json"
    f.write_text(json.dumps({"OpenDrawer": {"clusters": [
        {"x": 0.6, "y": 0.5, "psi_rel": np.pi, "n": 10}, {"x": 0.6, "y": -0.5, "psi_rel": np.pi, "n": 10}]}}))
    p, psi = np.array([1.0, 0.0]), np.pi          # front faces -x: the robot stands at x < 1 heading +x
    off, g = base_seen.choose("OpenDrawer", np.array([0.4, -0.4]), p, psi, file=f)
    assert off["y"] == 0.5 and np.allclose(g, [0.4, -0.5, 0.0], atol=1e-9)
    assert base_seen.goal_error([0, 0, 0.1], [0.03, 0.04, 0.0]) == (5.0, round(np.degrees(0.1), 1))


def test_clusters_split_by_side_and_wrap_yaw():
    xs = np.array([[0.6, 0.4, np.pi - 0.01], [0.62, 0.5, -np.pi + 0.01], [0.61, 0.45, np.pi]] * 4)
    c = base_seen.clusters(xs)
    assert len(c) == 1 and c[0]["n"] == 12
    assert abs(base_seen.wrap(c[0]["psi_rel"] - np.pi)) < 0.02             # not the arithmetic mean (~0)
    both = np.r_[xs, xs * [1, -1, 1]]
    assert len(base_seen.clusters(both)) == 2 and len(base_seen.clusters(both, split=False)) == 1


def test_ring_stays_in_image():
    uv = base_seen.ring(2, 250)
    assert len(uv) > 0 and uv.min() >= 0 and uv.max() < 256
    d = np.hypot(uv[:, 0] - 2, uv[:, 1] - 250)
    assert d.min() >= 5 and d.max() <= 26


def test_search_turns_until_found(monkeypatch):
    seen = iter([False, False, True])
    turns = []
    monkeypatch.setattr(base_seen, "perceive", lambda env, obs, ptr, s, **k: {"found": next(seen)})
    monkeypatch.setattr(base_seen, "turn_in_place", lambda env, obs, yaw: (turns.append(yaw) or obs, 10))
    obs = {"robot0_base_pos": np.zeros(3), "robot0_base_quat": np.array([0, 0, 0, 1.0])}
    _, per, steps, looks = base_seen.search(None, obs, None, "Open the drawer.")
    assert per["found"] and steps == 20 and looks == 3
    assert np.allclose(np.degrees(turns), [45, -45])


def test_search_is_bounded(monkeypatch):
    monkeypatch.setattr(base_seen, "perceive", lambda env, obs, ptr, s, **k: {"found": False})
    monkeypatch.setattr(base_seen, "turn_in_place", lambda env, obs, yaw: (obs, 5))
    obs = {"robot0_base_pos": np.zeros(3), "robot0_base_quat": np.array([0, 0, 0, 1.0])}
    _, per, steps, looks = base_seen.search(None, obs, None, "x")
    assert not per["found"] and looks == 1 + len(base_seen.SEARCH_TURNS)


def test_seen_mode_is_a_home_mode_and_needs_a_pointer():
    assert "gated_home_base_seen" in ladder.HOME_MODES
    s = ladder.Step("OpenDrawer", "Open the left drawer.", lambda e: True)
    with pytest.raises(ValueError):
        ladder.HOMERS["gated_home_base_seen"](None, {}, s)


def _fake(monkeypatch):
    from policy import predrive_eval
    obs = {"robot0_base_pos": np.zeros(3), "robot0_base_quat": np.array([0, 0, 0, 1.0])}
    env = type("E", (), {"drawer": object()})()
    monkeypatch.setattr(base_seen, "oracle_goal", lambda task, o, fx: np.array([0.3, 0.4, 0.0]))
    monkeypatch.setattr(predrive_eval, "_off", lambda o, fx: "0.60/0.47/-90")
    monkeypatch.setattr(ladder, "home_arm", lambda e, o, s=None: (o, {"home_steps": 4}))
    return predrive_eval, env, obs


def test_predrive_plain_does_nothing(monkeypatch):
    pe, env, obs = _fake(monkeypatch)
    o, cost, s = pe.predrive(env, obs, "OpenDrawer", "Open the right drawer.", "plain")
    assert s == "Open the right drawer." and cost["pre_steps"] == 0 and cost["oracle_goal_dist_cm"] == 50.0


def test_predrive_seen_counts_steps_and_renames_drawer_side(monkeypatch):
    pe, env, obs = _fake(monkeypatch)
    c = {k: "" for k in ("search_steps", "looks", "nav_err_m", "goal_err_cm", "goal_err_deg", "seen_conf",
                         "seen_cam", "facing_ok", "refined", "off_goal")}
    c.update(nav_steps=30, nav_reason="at_goal", seen_side="left")
    monkeypatch.setattr(base_seen, "place_base_seen", lambda e, o, t, l, p, fx=None: (o, c))
    o, cost, s = pe.predrive(env, obs, "OpenDrawer", "Open the right drawer.", "seen", pointer=object())
    assert s == "Open the left drawer." and cost["pre_steps"] == 34


def test_peaks_and_nearest_front_pick_the_drawer_ahead():
    prob = np.zeros((64, 64))
    prob[10, 10], prob[40, 50] = 0.5, 0.3            # strongest peak first
    prob[20, 20] = 0.05                             # below PEAK_FRAC of the max: dropped
    pk = base_seen.peaks(prob)
    assert [(r, c) for r, c, _ in pk] == [(10, 10), (40, 50)]
    u, v = base_seen.refine_uv(prob, 10, 10)
    assert abs(u - (10.5 * 4 - 0.5)) < 1e-6 and abs(v - (10.5 * 4 - 0.5)) < 1e-6
    beside = {"xy": [0.5, -0.5], "prob": 0.5}       # v1's argmax: a drawer already beside the robot
    ahead = {"xy": [0.5, 0.0], "prob": 0.3}
    behind = {"xy": [-0.2, 0.0], "prob": 0.9}
    assert base_seen.nearest_front([beside, ahead, behind]) is ahead
    assert base_seen.nearest_front([behind]) is None


def test_choose_side_word_picks_the_cluster(monkeypatch):
    offs = {"OpenDrawer": {"clusters": [{"x": 0.6, "y": 0.45, "psi_rel": np.pi, "n": 7},
                                         {"x": 0.6, "y": -0.45, "psi_rel": np.pi, "n": 13}]}}
    monkeypatch.setattr(base_seen, "_OFFS", offs)
    # drawer handle straight ahead 0.6 m, facing the robot (psi = heading + 180 deg)
    off_l, _ = base_seen.choose("OpenDrawer", [0, 0], [0.6, 0.0], np.pi, side="left")
    off_r, _ = base_seen.choose("OpenDrawer", [0, 0], [0.6, 0.0], np.pi, side="right")
    assert off_l["y"] > 0 and off_r["y"] < 0


def test_pick_map_nearest_on_the_named_side():
    near_right = {"p": np.array([0.5, -0.2, 0.8]), "prob": 0.2}
    far_left = {"p": np.array([0.6, 0.7, 0.8]), "prob": 0.9}
    near_left = {"p": np.array([0.5, 0.35, 0.8]), "prob": 0.1}
    c = [near_right, far_left, near_left]
    assert base_seen.pick_map(c, [0, 0], 0.0, side="left") is near_left
    assert base_seen.pick_map(c, [0, 0], 0.0, side="right") is near_right
    assert base_seen.pick_map(c, [0, 0], 0.0) is near_right
    # the side is taken in the start frame: a robot facing +y has its left at -x
    assert base_seen.pick_map([{"p": np.array([-0.5, 0.2, 0.8]), "prob": 0.5}], [0, 0], np.pi / 2,
                              side="left") is not None
    assert base_seen.pick_map([near_right], [0, 0], 0.0, side="left") is None


def test_map_fixtures_turns_only_while_missing_and_faces_back(monkeypatch):
    calls = {"turn": [], "look": 0}
    pose = {"yaw": 0.0}
    monkeypatch.setattr(base_seen, "base_pose", lambda obs: (np.zeros(2), pose["yaw"]))

    def fake_lift(env, obs, pointer, sentence, **kw):
        calls["look"] += 1
        # the drawer appears only after the robot turned left 45 deg (to its left in the start frame)
        if "drawer" in sentence and pose["yaw"] > 0.5:
            return [{"cam": "left", "u": 1, "v": 1, "p": np.array([0.3, 0.6, 0.8]), "prob": 0.5, "vis": 0.9,
                     "xy": [0, 0]}], {}, {}
        if "cabinet" in sentence:
            return [{"cam": "right", "u": 1, "v": 1, "p": np.array([0.6, 0.0, 1.4]), "prob": 0.5, "vis": 0.9,
                     "xy": [0, 0]}], {}, {}
        return [], {}, {}

    def fake_turn(env, obs, yaw, max_steps=80):
        calls["turn"].append(round(float(np.degrees(yaw))))
        pose["yaw"] = yaw
        return obs, 20
    monkeypatch.setattr(base_seen, "lift_peaks", fake_lift)
    monkeypatch.setattr(base_seen, "turn_in_place", fake_turn)
    monkeypatch.setattr(base_seen, "return_to", lambda env, obs, xy, yaw, max_steps: fake_turn(env, obs, yaw))
    monkeypatch.setattr(base_seen, "_facing", lambda vs, p, c, u, v, by, rng=None: (np.pi, 1, 0.5, 2))
    items = [(1, "OpenCabinet", "Open the cabinet doors."), (2, "OpenDrawer", "Open the left drawer.")]
    obs, fmap, cost = base_seen.map_fixtures(None, {}, items, pointer=None)
    assert calls["turn"] == [45, 0]                       # the first look-around turn, then back to the start heading
    assert cost == {"map_steps": 40, "map_looks": 2}
    assert fmap[1]["found"] and fmap[2]["found"] and fmap[2]["side"] == "left"
    assert np.allclose(fmap[2]["p"], [0.3, 0.6, 0.8]) and fmap[2]["look"] == 1


def test_map_mode_is_a_home_mode_and_charges_the_map_to_step_one():
    assert "gated_home_base_map" in ladder.HOME_MODES and "gated_home_base_map" in ladder.HOMERS
    seen = []

    def seg(env, runner, s, obs, budget, gated):
        seen.append(budget)
        return True, True, 1, obs, 0.0
    steps = [ladder.Step("OpenCabinet", "a", lambda e: True), ladder.Step("OpenDrawer", "b", lambda e: True)]
    obs = {"robot0_base_pos": np.zeros(3), "robot0_base_quat": np.array([0, 0, 0, 1.0]),
           "robot0_base_to_eef_pos": np.zeros(3), "robot0_gripper_qpos": np.zeros(2)}
    ladder.run_chain(None, None, steps, obs, True, home=True, budget=lambda t: 100, segment=seg,
                     homer=lambda e, o, s: (o, {"home_steps": 7, "home_cap": 0}),
                     measure_fn=lambda e, o, s: {"jd": 0, "off": "-"}, first_used=30)
    assert seen == [70, 93]
