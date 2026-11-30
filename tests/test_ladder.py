import numpy as np

from policy import ladder


def _obs():
    return {"robot0_base_pos": np.zeros(3), "robot0_base_quat": np.array([0, 0, 0, 1.0]),
            "robot0_base_to_eef_pos": np.zeros(3), "robot0_gripper_qpos": np.zeros(2)}


def _run(home, outcomes):
    """Fake segments with fixed outcomes; records budgets and homing calls."""
    calls, budgets = [], []
    steps = [ladder.Step(t, t, lambda e: True) for t in ("A", "B", "C")]

    def segment(env, runner, s, obs, budget, gated):
        budgets.append(budget)
        ok = outcomes[len(budgets) - 1]
        return ok, ok, 10, obs, 0.0

    def homer(env, obs, step):
        calls.append(len(budgets))
        assert step is steps[len(budgets)]          # the homer is told which step comes next
        return obs, {"home_steps": 7, "home_cap": 0}

    _, r = ladder.run_chain(None, None, steps, _obs(), gated=True, home=home, budget=lambda t: 100,
                            segment=segment, homer=homer, measure_fn=lambda e, o, s: {"jd": 0.0, "off": "-"})
    return r, calls, budgets


def test_gated_home_homes_between_steps_only():
    r, calls, budgets = _run(True, [True, True, True])
    assert calls == [1, 2]                      # before steps 2 and 3, never before step 1
    assert budgets == [100, 93, 93]             # homing steps count against the next step's budget
    assert r["nst"] == [10, 17, 17] and r["prev_kept"] == [1, 1] and len(r["home"]) == 2


def test_gated_stops_at_first_miss_and_plain_gated_never_homes():
    r, calls, _ = _run(True, [True, False, True])
    assert r["succ"] == [1, 0] and calls == [1]
    r, calls, budgets = _run(False, [True, True, True])
    assert calls == [] and budgets == [100, 100, 100] and r["home"] == []


def test_home_modes_are_gated_and_have_homers():
    for m in ladder.HOME_MODES:
        assert m in ladder.HOMERS
    assert ladder.HOMERS["gated_home"] is ladder.home_arm


def test_joint_goal_is_bounded_and_reaches_target():
    from policy import ladder_home
    q, qt = np.zeros(7), np.array([0.5, -0.1, 0, 0, 0, 0, 2.0])
    for _ in range(20):
        g = ladder_home.joint_goal(q, qt)
        assert np.abs(g - q).max() <= ladder_home.JOINT_STEP + 1e-12
        q = g
    assert np.allclose(q, qt)


def test_base_goal_puts_fixture_at_offset():
    """Placing the base at base_goal must give back the requested offset (forward, left, relative yaw)."""
    from types import SimpleNamespace
    from policy import ladder_home
    off = {"x": 0.6, "y": 0.06, "yaw_rel": 0.3}
    fx = SimpleNamespace(pos=np.array([1.2, -0.4, 0.9]), rot=-1.0)
    g = ladder_home.base_goal(fx.pos[:2], fx.rot, off)
    obs = {"robot0_base_pos": np.array([g[0], g[1], 0.0]),
           "robot0_base_quat": np.array([0, 0, np.sin(g[2] / 2), np.cos(g[2] / 2)])}
    x, y, w = ladder_home.fixture_offset(obs, fx)
    assert np.allclose([x, y, w], [0.6, 0.06, 0.3], atol=1e-9)


def test_choose_offset_picks_nearer_side(tmp_path):
    import json
    from types import SimpleNamespace
    from policy import ladder_home
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"fixture_offsets": {"OpenDrawer": {"clusters": [
        {"x": 0.6, "y": 0.48, "yaw_rel": 0.0}, {"x": 0.6, "y": -0.48, "yaw_rel": 0.0}]}}}))
    fx = SimpleNamespace(pos=np.array([1.0, 0.0, 0.5]), rot=0.0)
    obs = {"robot0_base_pos": np.array([0.4, 0.5, 0]), "robot0_base_quat": np.array([0, 0, 0, 1.0])}
    off, g = ladder_home.choose_offset("OpenDrawer", obs, fx, file=f)
    assert off["y"] == -0.48 and np.allclose(g, [0.4, 0.48, 0.0])
