"""Agent-wording fix (a): paraphrase augmentation of the text the policy reads (policy/paraphrase.py)."""
import json

import numpy as np
import pytest

from policy.paraphrase import (augment, kv_variants, name_variants, pluralize, scene_side, sentence_variants)

DRAWER = {"command": {"skill": "open", "object": {"name": "drawer", "point": [0.2, -0.6, 0.05]}, "target": None,
                      "source": None, "direction": None},
          "kv_text": "skill open object drawer", "lang": "Open the left drawer.", "object_cat": ""}
PICK = {"command": {"skill": "pick_place", "object": {"name": "apple"}, "target": {"name": "cabinet"},
                    "source": "counter", "direction": None},
        "kv_text": "skill pick place object apple from counter to cabinet",
        "lang": "Pick the apple from the counter and place it in the cabinet.", "object_cat": "apple"}
MICRO = {"command": {"skill": "press", "object": {"name": "microwave start button"}, "target": None,
                     "source": None, "direction": None},
         "kv_text": "skill press object microwave start button",
         "lang": "Press the start button on the microwave.", "object_cat": ""}


def test_plural_and_side():
    assert pluralize("apple") == "apples" and pluralize("glass") == "glasses" and pluralize("cherry") == "cherries"
    assert pluralize("flour bag") == "flour bags"
    assert scene_side("Open the left drawer.") == "left" and scene_side("Open the drawer.") is None


def test_drawer_variants_cover_agent_words_with_scene_side():
    v = kv_variants(DRAWER)
    assert "skill open object drawer" not in v              # the original is kept apart
    assert "skill open object drawer handle" in v
    assert "skill open object left drawer handle" in v and "skill open object left drawer" in v
    assert not any("right" in x for x in v)                 # side words agree with the instruction
    right = kv_variants({**DRAWER, "lang": "Open the right drawer."})
    assert "skill open object right drawer" in right and not any("left" in x for x in right)


def test_pick_variants_change_object_and_target_only():
    v = kv_variants(PICK)
    assert "skill pick place object apples from counter to cabinet" in v
    assert "skill pick place object apple from counter to cupboard" in v
    assert all(x.startswith("skill pick place object ") and " from counter to " in x for x in v)
    assert len(v) <= 32 and len(set(v)) == len(v)
    assert kv_variants(PICK) == v                           # deterministic (cached once, encoded once)


def test_sentence_variants():
    v = sentence_variants(DRAWER)
    assert "Please open the left drawer." in v and "Open the left drawer handle." in v
    assert not any("left left" in x or "right" in x for x in v)
    m = sentence_variants(MICRO)
    assert "Press the microwave start button on the microwave." in m
    assert not any("on the microwave on the microwave" in x for x in m)
    p = sentence_variants(PICK)
    assert "Pick the apple from the counter and place it in the cupboard." in p
    assert all(x != PICK["lang"] for x in p)


def test_name_variants_fixture_and_object():
    assert name_variants("drawer", "object", "Open the right drawer.")[0] == "drawer"
    assert "right drawer handle" in name_variants("drawer", "object", "Open the right drawer.")
    assert "faucet handle handle" not in name_variants("faucet handle", "object")
    assert "the apple" in name_variants("apple") and "an apple" in name_variants("apple")


def test_augment_probability():
    rng = np.random.default_rng(0)
    opts = ["a", "b"]
    assert all(augment("x", opts, 0.0, rng) == "x" for _ in range(50))
    assert all(augment("x", opts, 1.0, rng) in opts for _ in range(50))
    got = [augment("x", opts, 0.5, rng) for _ in range(2000)]
    assert 0.4 < got.count("x") / 2000 < 0.6
    assert augment("x", [], 1.0, rng) == "x"


class _FakeBase:
    """Two OpenDrawer episodes, 3 frames each, no images on disk."""
    tasks = ["OpenDrawer"]
    cams = ("left", "wrist")
    norm_stats = {}

    def __init__(self):
        st = np.zeros((6, 16))
        st[:, 6] = 1
        self.tables = [{"starts": np.array([0, 3]), "lens": np.array([3, 3]), "states": st,
                        "instr": ["Open the left drawer.", "Open the right drawer."]}]

    def __len__(self):
        return 6

    def instructions(self):
        return sorted(set(self.tables[0]["instr"]))

    def __getitem__(self, i):
        ep, t = divmod(i, 3)
        return {"task": 0, "episode": ep, "frame": t, "text": self.tables[0]["instr"][ep],
                "images": np.zeros((2, 256, 256, 3), np.uint8)}


@pytest.fixture
def labels_dir(tmp_path):
    rows = [{**DRAWER, "episode": 0, "grasp_world": [0.6, -0.2, 0.8], "place_world": None},
            {**DRAWER, "episode": 1, "lang": "Open the right drawer.", "grasp_world": [0.6, 0.2, 0.8],
             "place_world": None}]
    (tmp_path / "OpenDrawer.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return tmp_path


@pytest.mark.parametrize("fmt", ["kv_text", "sentence"])
def test_command_dataset_text_aug(labels_dir, fmt):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from policy.variants import CommandDataset
    base = _FakeBase()
    off = CommandDataset(base, fmt, labels_dir=labels_dir)
    on = CommandDataset(base, fmt, labels_dir=labels_dir, text_aug=1.0)
    assert set(off.instructions()) < set(on.instructions())
    seen = {on[i]["text"] for i in range(6) for _ in range(30)}
    assert seen <= set(on.instructions())                  # every text the policy reads was pre-encoded
    assert len(seen) > 4
    if fmt == "kv_text":
        assert {off[i]["text"] for i in range(6)} == {"skill open object drawer"}
        assert not any("right" in on[k]["text"] for k in range(3) for _ in range(20))   # ep 0 is a left drawer
    else:
        assert {off[i]["text"] for i in range(6)} == set(base.tables[0]["instr"])
