import numpy as np

from policy.commander.rules import centroid_pixel, parse, to_command
from rua_harness.command import Command, Ref, to_policy_text


def kv(p):
    return to_policy_text(Command(skill=p["skill"], object=Ref(p["object"]) if p["object"] else None,
                                  target=Ref(p["target"]) if p["target"] else None,
                                  source=p["source"], direction=p["direction"]))


def test_parse_drawer():
    p = parse("Open the left drawer.", "OpenDrawer")
    assert (p["skill"], p["object"], p["side"]) == ("open", "drawer", "left")
    assert kv(p) == "skill open object drawer"
    assert parse("Open the right drawer.", "OpenDrawer")["side"] == "right"


def test_parse_pick_place():
    p = parse("Pick the honey bottle from the counter and place it in the cabinet.", "PickPlaceCounterToCabinet")
    assert (p["object"], p["source"], p["target"]) == ("honey bottle", "counter", "cabinet")
    assert kv(p) == "skill pick place object honey bottle from counter to cabinet"
    assert p["prompts"] == {"object": ["honey bottle"], "target": ["cabinet"]}


def test_parse_microwave():
    p = parse("Press the start button on the microwave.", "TurnOnMicrowave")
    assert kv(p) == "skill press object microwave start button"
    assert p["prompts"]["object"][0] == "start button"


def test_to_command_and_centroid():
    p = parse("Open the left drawer.", "OpenDrawer")
    c = to_command(p, {"object": [10, 20]})
    assert c == {"skill": "open", "object": {"name": "drawer", "camera": "left", "uv": [10, 20]}}
    m = np.zeros((256, 256), bool)
    m[50:60, 100:110] = True
    m[50:60, 140:150] = True           # two blobs: the centroid (column 124.5) is off the mask
    u, v = centroid_pixel(m)
    assert m[v, u]
