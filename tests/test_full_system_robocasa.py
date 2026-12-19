from policy.full_system_robocasa import instruction, plan_ok, step_by_text
from policy.ladder import Step


def _cab():
    return [Step("OpenCabinet", "Open the cabinet door.", None), Step("PickPlaceCounterToCabinet",
            "Pick the apple from the counter and place it in the cabinet.", None),
            Step("OpenDrawer", "Open the left drawer.", None)]


def test_cab_order_needs_door_first():
    s = _cab()
    good = [s[0].sentence, s[1].sentence, s[2].sentence]
    assert plan_ok("cab", s, good)
    assert plan_ok("cab", s, [s[2].sentence, s[0].sentence, s[1].sentence])
    assert not plan_ok("cab", s, [s[1].sentence, s[0].sentence, s[2].sentence])
    assert not plan_ok("cab", s, [s[0].sentence, s[1].sentence])


def test_instruction_and_lookup():
    s = _cab()
    text = instruction("cab", s)
    assert "apple" in text and "drawer" in text and "Open the cabinet" not in text
    names = {x.sentence: x for x in s}
    s[2].sentence = "Open the right drawer."          # renamed by a seam drive
    assert step_by_text(names, "open the left drawer") is s[2]
    assert step_by_text(names, "open the fridge") is None


def test_run_alone_stops_on_success_and_horizon():
    import numpy as np
    from policy.full_system_robocasa import alone_stats_task, run_alone

    class Env:
        n = 0

        def step(self, a):
            self.n += 1
            return {}, 0, False, {}

    class Runner:
        calls = 0

        def act(self, obs):
            self.calls += 1
            return np.zeros((16, 12))
    env, r = Env(), Runner()
    blip = Step("OpenCabinet", "a", lambda e: e.n == 3)          # true once, then lost
    late = Step("OpenDrawer", "b", lambda e: e.n >= 10)
    _, t, ever = run_alone(env, r, [late], {}, 100)
    assert (t, ever, r.calls) == (10, [True], 2)                             # 8 executed per call
    env.n = 0
    _, t, ever = run_alone(env, r, [blip, late], {}, 20)
    assert (t, ever) == (20, [True, True])                                    # never both at once: runs to the horizon
    assert alone_stats_task("sink", "base") == "PickPlaceSinkToCounter"
    assert alone_stats_task("sink", "OpenCabinet") == "OpenCabinet"
