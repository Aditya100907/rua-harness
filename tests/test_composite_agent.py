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
