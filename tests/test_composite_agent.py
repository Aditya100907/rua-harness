from policy.commander.composite_agent import SKILLS, parse_json
from policy.commander.open_model import server_url
from policy.composite import NAME_MAP, stages_done


def test_parse_json_plain_and_wrapped():
    assert parse_json('{"action": "done", "thought": "x"}')["action"] == "done"
    t = '<think>plan {not json}</think>Here:\n```json\n{"action": "run_skill", "skill": "OpenDrawer", "sentence": "open the drawer"}\n```'
    assert parse_json(t)["skill"] == "OpenDrawer"
    assert parse_json("no json here") is None


def test_stages_done():
    assert stages_done("lifted=1 placed=0 pressed=1") == (2, 3)
    assert stages_done("") == (0, 0)


def test_server_url_strips_v1():
    assert server_url("http://h:8008/v1") == "http://h:8008"
    assert server_url("http://h:8000/") == "http://h:8000"


def test_skills_are_the_18_atomic_tasks():
    from robocasa.utils.dataset_registry import TARGET_TASKS
    assert set(SKILLS) == set(TARGET_TASKS["atomic_seen"])
    assert set(NAME_MAP.values()) <= set(SKILLS)


def test_system_prompt_options():
    from policy.commander.composite_agent import SYSTEM, system_prompt
    base = system_prompt(40, 15, 100)
    assert base == SYSTEM.format(skills="\n".join(f"  {k}: {v}" for k, v in SKILLS.items()), max_s=40, turns=15,
                                 robot_s=100)
    full = system_prompt(40, 15, 100, names=True, skill_first=True, default_time=True)
    assert "max_seconds" not in full and '"object":' in full and "first reply" in full


def test_build_command_canonical():
    from policy.commander.composite_agent import build_command
    from policy.hexashell_tool.canon import training_sentence
    from rua_harness.command import to_policy_text
    c, obj = build_command("TurnOnSinkFaucet", {"object": "the sink tap", "direction": "on"}, True)
    assert to_policy_text(c) == "skill turn object faucet handle direction on"
    c, obj = build_command("PickPlaceCounterToStove", {"object": "kettle", "target": "front left burner"}, True,
                           ["kettle", "bowl"])
    assert c.object.name == "kettle" and c.source == "counter" and c.skill == "pick_place"
    c, obj = build_command("OpenDrawer", {"object": "left drawer handle"}, True)
    assert training_sentence(c, "OpenDrawer", obj) == "Open the left drawer."
    c, _ = build_command("TurnOnMicrowave", {"object": "start button", "direction": "on"}, True)
    assert c.direction is None and training_sentence(c, "TurnOnMicrowave") == "Press the start button on the microwave."
    # no names given: the skill's template fills the required fields
    c, _ = build_command("SlideDishwasherRack", {}, False)
    assert to_policy_text(c) == "skill slide object top dishwasher rack direction out"


def test_build_command_navigate_keeps_agent_destination():
    from policy.commander.composite_agent import build_command
    c, _ = build_command("NavigateKitchen", {"target": "sink"}, True)
    assert c.target.name == "sink"
    c, _ = build_command("NavigateKitchen", {"object": "dining counter"}, True)
    assert c.target.name == "dining counter"
