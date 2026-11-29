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

    def homer(env, obs):
        calls.append(len(budgets))
        return obs, {"home_steps": 7, "home_cap": 0}

    _, r = ladder.run_chain(None, None, steps, _obs(), gated=True, home=home, budget=lambda t: 100,
                            segment=segment, homer=homer)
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
