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


def test_ifunsure_homes_only_above_threshold_and_logs_disagreement():
    """gated_home_ifunsure: disagreement is measured at every step start; the arm is homed before a later step only
    when it is above thr, and measured again after homing."""
    steps = [ladder.Step(t, t, lambda e: True) for t in ("A", "B", "C")]
    dis = {"A": 0.1, "B": 0.9, "C": 0.2}
    calls, budgets = [], []

    def segment(env, runner, s, obs, budget, gated):
        budgets.append(budget)
        return True, True, 10, obs, 0.0

    def homer(env, obs, step):
        calls.append(step.task)
        dis[step.task] = 0.05                       # homing makes the members agree
        return obs, {"home_steps": 7, "home_cap": 0}

    _, r = ladder.run_chain(None, None, steps, _obs(), gated=True, home=True, budget=lambda t: 100,
                            segment=segment, homer=homer, measure_fn=lambda e, o, s: {"jd": 0.0, "off": "-"},
                            ens_fn=lambda e, o, s: dis[s.task], thr=0.5)
    assert calls == ["B"] and r["reset"] == [1, 0]
    assert r["ens"] == [0.1, 0.9, 0.2] and r["ens_post"] == [None, 0.05, None]
    assert budgets == [100, 93, 100] and r["nst"] == [10, 17, 10]
    assert ladder.HOMERS["gated_home_ifunsure"] is ladder.home_arm


def test_always_home_with_ensemble_logs_before_and_after():
    steps = [ladder.Step(t, t, lambda e: True) for t in ("A", "B")]
    _, r = ladder.run_chain(None, None, steps, _obs(), gated=True, home=True, budget=lambda t: 100,
                            segment=lambda *a: (True, True, 10, a[3], 0.0),
                            homer=lambda e, o, s: (o, {"home_steps": 3, "home_cap": 0}),
                            measure_fn=lambda e, o, s: {"jd": 0.0, "off": "-"}, ens_fn=lambda e, o, s: 0.3)
    assert r["reset"] == [1] and r["ens"] == [0.3, 0.3] and r["ens_post"] == [None, 0.3]


def test_ens_disagreement_mean_pairwise_rms():
    a = np.zeros((16, 3))
    c = np.stack([a, a + 1.0, a + 3.0])               # pairwise RMS 1, 3, 2
    assert np.isclose(ladder.ens_disagreement(c), 2.0)
    assert ladder.ens_disagreement(np.stack([a, a])) == 0.0


def test_ensemble_normalizes_with_acting_runner_and_drops_constant_dims():
    from policy.data import Quantile

    class R:
        def __init__(self, off):
            self.off, self.quant, self.tasks = off, (None, Quantile([0, 0, 5], [2, 2, 5])), []

        def set_task(self, task, sentence):
            self.tasks.append((task, sentence))

        def act(self, obs):
            x = np.ones((16, 3)) + self.off
            x[:, 2] = 5 + 10 * self.off               # constant dimension: ignored
            return x

    main, m1, m2 = R(0.0), R(1.0), R(2.0)
    d = ladder.Ensemble(main, [m1, m2])(None, {}, ladder.Step("T", "do it", None))
    assert abs(d - (1 + 2 + 1) / 3) < 1e-3 and m2.tasks == [("T", "do it")]


class _FakeRunner:
    def __init__(self, fmt):
        self.format, self.env, self.calls = fmt, None, []

    def set_task(self, task, instruction, env=None, **kw):
        self.calls.append((task, instruction, env))
        return {"text": instruction}


class _FakeEnv:
    def __init__(self):
        self.drawer = "base env drawer"
        self.sim = "sim"


def test_fixture_view_overrides_only_the_step_fixture():
    env = _FakeEnv()
    v = ladder.FixtureView(env, {"drawer": "chosen drawer", "fxtr": "chosen cabinet"})
    assert v.drawer == "chosen drawer" and v.fxtr == "chosen cabinet" and v.sim == "sim"
    s = ladder.Step("OpenCabinet", "Open the cabinet door.", lambda e: True, fixture="cab fx")
    assert ladder.step_env(env, s).fxtr == "cab fx"               # simlib.truth: OpenCabinet -> "fxtr"
    s = ladder.Step("OpenDrawer", "Open the left drawer.", lambda e: True, fixture="drawer fx")
    assert ladder.step_env(env, s).drawer == "drawer fx"
    s = ladder.Step("PickPlaceCounterToCabinet", "Pick ...", lambda e: True, fixture=None)
    assert ladder.step_env(env, s) is env                          # base task: the env itself


def test_set_step_sentence_unchanged_point_formats_get_the_step_fixture():
    env = _FakeEnv()
    s = ladder.Step("OpenDrawer", "Open the left drawer.", lambda e: True, fixture="drawer fx")
    r = _FakeRunner("sentence")
    ladder.set_step(r, env, s)
    assert r.calls == [("OpenDrawer", "Open the left drawer.", None)] and r.env is None
    for fmt in ladder.POINT_FORMATS:
        r = _FakeRunner(fmt)
        ladder.set_step(r, env, s)
        (task, _, e), = r.calls
        assert task == "OpenDrawer" and e.drawer == "drawer fx" and r.env is env
    import pytest
    with pytest.raises(ValueError):
        ladder.set_step(_FakeRunner("pose_path"), env, s)


def test_map1_builds_the_map_once_at_the_first_seam_and_charges_it_there():
    built, placed = [], []

    def home(env, obs, step):
        return obs, {"home_steps": 5}

    def build(env, obs, steps, pointer):
        built.append(len(steps))
        return obs, {"map_steps": 20, "map_looks": 1}

    def place(env, obs, step):
        placed.append(step)
        return obs, {"home_steps": 3, "home_cap": 0}

    homer, ctx = ladder.map_at_first_seam(pointer="P", build=build, home=home, place=place)
    steps = [ladder.Step(t, t, lambda e: True) for t in ("A", "B", "C")]
    ctx.update(steps=steps, mrow=None)
    _, h1 = homer(None, {}, steps[1])
    _, h2 = homer(None, {}, steps[2])
    assert built == [3] and placed == [steps[1], steps[2]]
    assert h1["home_steps"] == 5 + 20 + 3 and h2["home_steps"] == 3
    assert ctx["mrow"]["map_steps"] == 20
    assert "gated_home_base_map1" in ladder.HOME_MODES and "gated_home_base_map1" in ladder.SEEN_MODES


def test_restore_homer_keeps_earlier_steps_effects():
    calls = []

    def restore(env, q0, keep):
        calls.append(set(keep))
        return [], 0.0

    homer, ctx = ladder.restore_homer(home=lambda e, o, s: (o, {"home_steps": 4}),
                                      keep_fn=lambda e, s: {s.task + "_j"}, restore=restore)
    steps = [ladder.Step(t, t, lambda e: True) for t in ("A", "B", "C")]
    ctx.update(steps=steps, q0={})
    _, h = homer(None, {}, steps[1])
    homer(None, {}, steps[2])
    assert calls == [{"A_j"}, {"A_j", "B_j"}] and h["restored"] == 0 and h["home_steps"] == 4


def test_step_states_keyed_by_chain(tmp_path, monkeypatch):
    """Saved step-start states carry the chain name: chains share seed numbers, so two chains must not overwrite
    each other's states, and a replay must load its own chain's state."""
    import numpy as np
    from policy import ladder

    class _State:
        def __init__(self, v):
            self.v = v

        def flatten(self):
            return np.array([self.v], float)

    class _Sim:
        def __init__(self, v):
            self.v, self.loaded = v, None

        def get_state(self):
            return _State(self.v)

        def set_state_from_flattened(self, x):
            self.loaded = float(x[0])

        def forward(self):
            pass

    class _Env:
        def __init__(self, v):
            self.sim = _Sim(v)

    monkeypatch.setenv("RUA_SAVE_STEP_STATES", str(tmp_path))
    for chain, v in (("fix", 1.0), ("cab", 2.0)):
        ladder._STATE_SEED.update(seed=2005, chain=chain)
        ladder.save_step_state(_Env(v), 0, 7)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cab_2005_0.npz", "fix_2005_0.npz"]
    monkeypatch.setenv("RUA_REPLAY_DIR", str(tmp_path))
    e = _Env(0.0)
    assert ladder.load_step_state(e, "fix", 2005, 0) == 7 and e.sim.loaded == 1.0
    assert ladder.load_step_state(e, "cab", 2005, 1) is None
    ladder._STATE_SEED.update(seed=None, chain="")


def test_step_pointer_hook(monkeypatch):
    """RUA_STEP_POINTER: with a pointing model loaded, each step's command goes through pointer_command (kv_text
    words) and its errors are logged; without one, or for a runner with no command (sentence), nothing happens."""
    from policy import ladder, eval_pointer
    calls = []

    def fake(model, env, obs, cmd, text, *a, **k):
        calls.append(text)
        cmd["grasp_world"] = [9, 9, 9]
        return {"grasp_err_cm": 3.2}

    monkeypatch.setattr(eval_pointer, "pointer_command", fake)

    class R:
        def __init__(self):
            self.cmd = {"kv_text": "obj=handle", "grasp_world": [0, 0, 0], "place_world": [0, 0, 0],
                        "has": [True, False]}

    ladder._STEP_POINTER.update(model=None, log=[])
    ladder.perceive_step_command(None, R(), {})
    assert calls == [] and ladder._STEP_POINTER["log"] == []
    ladder._STEP_POINTER["model"] = object()
    r = R()
    ladder.perceive_step_command(None, r, {})
    assert calls == ["obj=handle"] and r.cmd["grasp_world"] == [9, 9, 9]
    assert ladder._STEP_POINTER["log"] == ["grasp_err_cm=3.2"]

    class S:
        cmd = None

    ladder.perceive_step_command(None, S(), {})
    assert len(calls) == 1
    ladder._STEP_POINTER.update(model=None, log=[])


def test_step_pointer_face(monkeypatch):
    """RUA_STEP_POINTER_FACE=1: a cabinet pick-place step takes its place point from the cabinet face when found;
    other tasks keep the pointer's place point."""
    import numpy as np
    from policy import ladder, eval_pointer

    def fake_ptr(model, env, obs, cmd, text, *a, **k):
        cmd["place_world"] = [5.0, 5.0, 5.0]
        return {"grasp_err_cm": 1.0, "place_err_cm": 90.0}

    monkeypatch.setattr(eval_pointer, "pointer_command", fake_ptr)
    monkeypatch.setattr(eval_pointer, "place_from_face", lambda *a, **k: {"found": True, "p": np.array([0.0, 0.1, 0.0])})
    monkeypatch.setenv("RUA_STEP_POINTER_FACE", "1")

    class R:
        def __init__(self):
            self.cmd = {"kv_text": "x", "grasp_world": [0, 0, 0], "place_world": [0.0, 0.0, 0.0], "has": [True, True]}

    class St:
        def __init__(self, task):
            self.task = task

    ladder._STEP_POINTER.update(model=object(), log=[])
    r = R()
    ladder.perceive_step_command(None, r, {}, St("PickPlaceCounterToCabinet"))
    assert list(r.cmd["place_world"]) == [0.0, 0.1, 0.0]
    assert ladder._STEP_POINTER["log"][-1] == "grasp_err_cm=1.0/place_err_cm=10.0/face_found=1"
    r2 = R()
    ladder.perceive_step_command(None, r2, {}, St("PickPlaceSinkToCounter"))
    assert r2.cmd["place_world"] == [5.0, 5.0, 5.0]
    ladder._STEP_POINTER.update(model=None, log=[])


def _retry(outcomes, caps, budget=200, home_steps=10, seg_steps=None):
    """retry_segment over a fake segment: outcomes per try; seg_steps steps used per try (default: all given)."""
    calls, homes, log = [], [], []

    def segment(env, runner, s, obs, b, gated):
        calls.append(b)
        ok = outcomes[len(calls) - 1]
        return ok, ok, (seg_steps or b) if not ok else 5, obs, 1.0

    def home(env, obs, step):
        homes.append(1)
        return obs, {"home_steps": home_steps}

    seg = ladder.retry_segment(caps, segment=segment, home=home, log=log)
    out = seg(None, None, ladder.Step("A", "a", lambda e: True), {}, budget, True)
    return out, calls, homes, log


def test_retry_runs_to_cap_homes_and_tries_again_within_the_budget():
    (ok, ever, used, _, ms), calls, homes, log = _retry([False, False, True], {"A": 60})
    assert ok and ever and calls == [60, 60, 60] and len(homes) == 2
    assert used == 60 + 10 + 60 + 10 + 5 and ms == 3.0 and log == [("A", 3, 1)]


def test_retry_last_try_gets_only_what_is_left_and_stops_under_the_minimum():
    (ok, _, used, _, _), calls, homes, log = _retry([False] * 9, {"A": 90})
    # 200 budget: 90 + home 10, then min(90, 100) = 90 -> 10 left, under the minimum: stop without homing
    assert not ok and calls == [90, 90] and len(homes) == 1 and used == 190 and log == [("A", 2, 0)]


def test_no_cap_means_one_try_with_the_whole_budget():
    (ok, _, used, _, _), calls, homes, log = _retry([False], {})
    assert not ok and calls == [200] and homes == [] and used == 200
