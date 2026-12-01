"""Filtering rules of the held-out object split v2 (policy/heldout.py), on a toy catalog. No simulator."""
import pytest

pytest.importorskip("scipy")
from policy import heldout as H  # noqa: E402


def _scene(ep, *objs):
    return {"episode": ep, "objects": [{"name": n, "cat": c, "model": ""} for n, c in objs]}


def test_twin_rules():
    assert H.twin_reason("lemon", "lemon_wedge") == "name contains the other"
    assert H.twin_reason("water_bottle", "bottled_water") == "synonym or look-alike"
    assert H.twin_reason("water_bottle", "syrup_bottle") == "same head noun"
    assert H.twin_reason("kebabs", "kebab_skewer") == "name contains the other"
    assert H.twin_reason("apple", "banana") == ""
    assert H.twin_reason("cup", "cupcake") == ""
    assert H.twin_reason("can", "candle") == ""
    assert H.twin_reason("apple", "apple") == ""
    assert H.twin_reason("pot", "pan", groups={"pots_and_pans": {"pot", "pan"}}).startswith("narrow")
    assert H.twin_reason("pot", "pan", groups={"cookware": {"pot", "pan", "a", "b", "c"}}) == ""
    assert H.twin_reason("x_1", "y_2", models={"x_1": {"m"}, "y_2": {"m"}}) in ("shares a mesh", "same head noun")


def test_near_twins_one_hop():
    tw = H.near_twins(["lemon"], {"lemon", "lemon_wedge", "lime", "apple"})
    assert tw == {"lemon": {"lemon_wedge": "name contains the other", "lime": "synonym or look-alike"}}


def _toy():
    cat = {
        "PickPlaceCounterToCabinet": [
            _scene(0, ("obj", "apple"), ("distr", "bowl")),             # train
            _scene(1, ("obj", "kiwi"), ("distr", "bowl")),              # train
            _scene(2, ("obj", "lemon"), ("distr", "bowl")),             # pool: bowl far away, kept
            _scene(3, ("obj", "lemon"), ("distr", "bowl")),             # pool: bowl near the target, excluded
            _scene(4, ("obj", "apple"), ("distr", "lemon_wedge")),      # twin of a held-out object: dropped
            _scene(5, ("obj", "lemon"), ("distr", "lemon_wedge")),      # pool: twin nearby is not familiar, kept
            _scene(6, ("obj", "lemon"), ("distr", "kiwi")),             # pool: kiwi on the usual spot, excluded
        ],
        "OpenDrawer": [
            _scene(0, ("distr", "lemon")),                              # held-out distractor: dropped
            _scene(1, ("distr", "apple")),                              # train
        ],
    }
    p = {0: {"obj": [0.5, 0.0, 0.4], "distr": [0.5, 0.5, 0.4]},
         1: {"obj": [0.5, 0.02, 0.4], "distr": [0.5, 0.5, 0.4]},
         2: {"obj": [0.5, -0.3, 0.4], "distr": [0.5, 0.5, 0.4]},
         3: {"obj": [0.5, -0.3, 0.4], "distr": [0.5, -0.25, 0.4]},
         4: {"obj": [0.5, 0.0, 0.4], "distr": [0.5, 0.5, 0.4]},
         5: {"obj": [0.5, -0.3, 0.4], "distr": [0.5, -0.28, 0.4]},
         6: {"obj": [0.5, -0.3, 0.4], "distr": [0.5, 0.01, 0.4]}}
    return cat, {"PickPlaceCounterToCabinet": p}


def test_build_v2_rules():
    cat, pos = _toy()
    held = ["lemon"]
    twins = H.near_twins(held, {"lemon", "lemon_wedge", "apple", "kiwi", "bowl"})
    s = H.build_v2(cat, pos, held, twins, radius=0.10, seed=0)
    assert s["train"]["PickPlaceCounterToCabinet"] == [0, 1]
    assert s["train"]["OpenDrawer"] == [1]
    ex = {e["episode"] for e in s["pool_excluded"]["PickPlaceCounterToCabinet"]}
    assert ex == {3, 6}
    kept = s["val"]["PickPlaceCounterToCabinet"] + s["test"]["PickPlaceCounterToCabinet"]
    assert sorted(kept) == [2, 5]
    assert "OpenDrawer" not in s["val"]
    c = s["counts"]["OpenDrawer"]
    assert (c["lost"], c["dropped_banned_object"]) == (1, 1)
    assert s["usual_spot_base"]["PickPlaceCounterToCabinet"] == [0.5, 0.01, 0.4]


def test_minus_last():
    assert H.minus_last({"A": [0, 5, 8, 9]}, {"A": 10}, k=2) == {"A": [0, 5]}


def test_choose_heldout_from_pick_targets_only():
    cat = {"PickPlaceCounterToCabinet": [_scene(i, ("obj", c)) for i, c in enumerate("abcdefghij")],
           "OpenDrawer": [_scene(0, ("obj", "zzz"))]}
    h = H.choose_heldout(cat, frac=0.2, seed=0)
    assert len(h) == 2 and "zzz" not in h and h == H.choose_heldout(cat, frac=0.2, seed=0)


def test_decor_from_xml_and_candidates():
    xml = ('<mesh file="/x/objects/lightwheel/cinnamon/Cinnamon001/visual/a.obj"/>'
           '<mesh file="/x/objects/lightwheel/honey_bottle/HoneyBottle008/visual/a.obj"/>')
    objs = [{"name": "obj", "cat": "honey_bottle", "model": "lightwheel/honey_bottle/HoneyBottle008"}]
    dec = H.decor_objects(xml, objs)
    assert [d["cat"] for d in dec] == ["cinnamon"] and dec[0]["decor"]
    cat = {"PickPlaceCounterToCabinet": [
        {"episode": 0, "objects": objs + dec},
        _scene(1, ("obj", "cinnamon")), _scene(2, ("obj", "paprika")), _scene(3, ("obj", "apple"))]}
    keep, rej = H.candidates(cat)
    assert keep == ["apple", "honey_bottle"]
    assert rej["cinnamon"] == "appears as kitchen decor" and rej["paprika"].startswith("near-twin of decor")


def test_decor_position_counts_as_familiar():
    cat, pos = _toy()
    cat["PickPlaceCounterToCabinet"][0]["objects"].append({"name": "decor", "cat": "plant", "model": "", "decor": True})
    pos["PickPlaceCounterToCabinet"][2]["fx:plant_1|plant"] = [0.5, -0.32, 0.4]   # decor next to the target
    s = H.build_v2(cat, pos, ["lemon"], H.near_twins(["lemon"], {"lemon", "lemon_wedge"}), radius=0.10)
    ex = {e["episode"]: e["why"] for e in s["pool_excluded"]["PickPlaceCounterToCabinet"]}
    assert 2 in ex and "plant" in ex[2]


def test_dominant_target_not_a_candidate():
    cat = {"PickPlaceToasterToCounter": [_scene(i, ("obj", "sandwich_bread")) for i in range(9)] + [_scene(9, ("obj", "apple"))]}
    keep, rej = H.candidates(cat)
    assert keep == ["apple"] and "sandwich_bread" in rej


def test_bundle_decor_rules():
    bowl = {"name": "decor", "cat": "fruit_bowl", "model": "", "decor": True}
    rows = [{"episode": i, "objects": [{"name": "obj", "cat": "kiwi" if i < 2 else f"x{i}", "model": ""}]
             + ([bowl] if i < 1 else [])} for i in range(10)]
    cat = {"PickPlaceCounterToCabinet": rows}
    contents = {"fruit_bowl": {"banana", "kiwi"}}
    implied, excluded, sh = H.bundle_rules(cat, contents)      # bowl in 10% of scenes: contents implied
    assert implied == {"fruit_bowl": {"banana", "kiwi"}} and not excluded
    assert "banana" in H.scene_cats(rows[0], implied) and "banana" not in H.scene_cats(rows[5], implied)
    for r in rows[:6]:
        r["objects"].append(bowl)
    implied, excluded, sh = H.bundle_rules(cat, contents)      # bowl in 60%: contents not candidates
    assert not implied and set(excluded) == {"banana", "kiwi"}
    keep, rej = H.candidates(cat, excluded=excluded)
    assert "kiwi" not in keep and "fruit_bowl" in rej["kiwi"]
