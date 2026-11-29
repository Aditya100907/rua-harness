"""Agent-wording fix (b): run_skill-side canonicalizer (policy/hexashell_tool/canon.py)."""
import pytest

from policy.hexashell_tool.canon import canonicalize, canonicalize_command, task_vocab
from rua_harness.command import ATOMIC_SEEN, Command, Ref, to_policy_text


@pytest.mark.parametrize("task,said,want", [
    ("OpenDrawer", "drawer handle", "drawer"),
    ("OpenDrawer", "left drawer handle", "drawer"),
    ("OpenDrawer", "right drawer", "drawer"),
    ("OpenDrawer", "Drawers", "drawer"),
    ("TurnOnMicrowave", "start button", "microwave start button"),
    ("TurnOnMicrowave", "the start button on the microwave", "microwave start button"),
    ("TurnOffStove", "front left knob", "front left stove knob"),
    ("TurnOnSinkFaucet", "tap", "faucet handle"),
    ("SlideDishwasherRack", "top rack", "top dishwasher rack"),
    ("OpenCabinet", "left cabinet door handle", "cabinet door"),
])
def test_fixture_names(task, said, want):
    assert canonicalize(said, task_vocab(task)) == want


def test_unrelated_word_is_kept():
    assert canonicalize("bowl", task_vocab("OpenDrawer")) == "bowl"
    assert canonicalize("door", task_vocab("TurnOnMicrowave")) == "door"
    assert canonicalize(None, ["drawer"]) is None and canonicalize("x", []) == "x"


def test_pick_objects_use_scene_categories():
    cats = ["apple", "flour_bag", "red_onion"]
    v = task_vocab("PickPlaceCounterToCabinet", "object", cats)
    assert v == ["apple", "flour bag", "red onion"]
    assert canonicalize("red apple", v) == "apple"
    assert canonicalize("apples", v) == "apple"
    assert canonicalize("the flour bag", v) == "flour bag"
    assert canonicalize("onion", v) == "red onion"
    assert canonicalize("bowl", v) == "bowl"
    # without a scene list the task's example object is the only candidate
    assert task_vocab("PickPlaceCounterToCabinet", "object") == ["apple"]


def test_targets():
    v = task_vocab("PickPlaceCounterToCabinet", "target")
    assert canonicalize("cupboard", v) == "cabinet" and canonicalize("the cabinet", v) == "cabinet"
    assert canonicalize("coffee maker", task_vocab("CoffeeSetupMug", "target")) == "coffee machine"


def test_every_training_name_maps_to_itself():
    for task, t in ATOMIC_SEEN.items():
        for role in ("object", "target"):
            if t.get(role):
                assert canonicalize(t[role], task_vocab(task, role)) == t[role]


def test_canonicalize_command_keeps_points_and_builds_training_text():
    cmd = Command(skill="open", object=Ref("left drawer handle", [0.1, 0.2, 0.3]))
    out = canonicalize_command(cmd, "OpenDrawer")
    assert to_policy_text(out) == "skill open object drawer" and out.object.point == [0.1, 0.2, 0.3]
    assert cmd.object.name == "left drawer handle"           # the input is not changed


def test_training_sentence_keeps_agent_side_and_uses_training_phrasing():
    from policy.hexashell_tool.canon import canonicalize_agent_command, training_sentence
    from rua_harness.command import to_sentence
    c = canonicalize_agent_command(Command(skill="open", object=Ref("right drawer handle")), "OpenDrawer")
    assert training_sentence(c, "OpenDrawer", "right drawer handle") == "Open the right drawer."
    assert training_sentence(c, "OpenDrawer", "drawer handle") == "Open the drawer."
    m = canonicalize_agent_command(Command(skill="press", object=Ref("start button"), direction="on"),
                                   "TurnOnMicrowave")
    assert m.direction is None and to_policy_text(m) == "skill press object microwave start button"
    assert training_sentence(m, "TurnOnMicrowave", "start button") == "Press the start button on the microwave."
    p = canonicalize_agent_command(Command(skill="pick_place", object=Ref("red apple"), target=Ref("cupboard")),
                                   "PickPlaceCounterToCabinet", ["apple", "bowl"])
    assert to_sentence(p) == "Pick the apple from the counter and place it in the cabinet."
    assert training_sentence(p, "PickPlaceCounterToCabinet", "red apple") == to_sentence(p)
    # a direction the task's training text does have is kept
    s = canonicalize_agent_command(Command(skill="turn", object=Ref("front left knob"), direction="off"),
                                   "TurnOffStove")
    assert s.direction == "off"
