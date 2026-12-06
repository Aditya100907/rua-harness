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
