"""Canonical wording for sentence checkpoints, from the training sentences themselves.

The 18-task sentence policy was trained on RoboCasa's own instructions, one small set per atomic task
(policy/commander/training_sentences.json: every distinct instruction in each atomic task's target demos,
read from meta/tasks.jsonl on Nov 29). The agent writes its own sentence ("turn the faucet handle to start
the water"); `canonical_sentence` puts it back on the training wording of the skill it chose:
  - pick-and-place skills (PickPlace*, CoffeeSetupMug): the training template "Pick the X from the S and place
    it in/on the T." with the agent's object (mapped onto the scene's object categories when close), source and
    target words;
  - every other skill: the nearest training sentence of that skill (word overlap), keeping the agent's on/off
    when the training sentence has the other one ("turn on the left burner" -> "Turn on the left burner of the
    stove.", the training text only has "Turn off ...").
Words only: the agent's words, the skill, and optionally the scene's object category list. No positions.
"""
from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

PICK_SKILLS = {"PickPlaceCounterToCabinet", "PickPlaceCounterToStove", "PickPlaceDrawerToCounter",
               "PickPlaceSinkToCounter", "PickPlaceToasterToCounter", "CoffeeSetupMug"}
IN_WORDS = {"cabinet", "pan", "pot", "sink", "drawer", "cup", "glass", "bowl", "basket", "microwave", "fridge",
            "oven", "mug", "box", "container", "jar"}
STOP = {"the", "a", "an", "of", "to", "please", "then", "and", "it", "its", "that", "this", "robot"}


@lru_cache(None)
def sentences() -> dict:
    return json.loads((Path(__file__).with_name("training_sentences.json")).read_text())


def _words(s: str) -> list[str]:
    from policy.hexashell_tool.canon import singular
    return [singular(w) for w in re.sub(r"[^a-z ]+", " ", str(s or "").lower().replace("-", " ")).split()
            if w not in STOP]


def _clean(name: str | None) -> str:
    """'the red bowl ' -> 'red bowl'."""
    ws = re.sub(r"[^a-z0-9 \-]+", " ", str(name or "").lower()).split()
    while ws and ws[0] in ("the", "a", "an"):
        ws = ws[1:]
    return " ".join(ws)


def _nearest(agent: str, cands: list[str]) -> str:
    a = _words(agent)
    best, bs = cands[0], -1.0
    for c in cands:
        cw = _words(c)
        overlap = len(set(a) & set(cw)) / max(1, len(set(cw)))
        ratio = difflib.SequenceMatcher(None, " ".join(a), " ".join(cw)).ratio()
        s = overlap + 0.3 * ratio
        if s > bs:
            best, bs = c, s
    return best


def _on_off(agent: str, chosen: str) -> str:
    a = set(_words(agent))
    if "on" in a and "off" not in a and re.search(r"\boff\b", chosen):
        return re.sub(r"\boff\b", "on", chosen)
    if "off" in a and "on" not in a and re.search(r"\bturn on\b", chosen, re.I):
        return re.sub(r"\b([Tt])urn on\b", r"\1urn off", chosen)
    return chosen


def _pick_parts(sentence: str) -> tuple[str | None, str | None, str | None]:
    """Object, source and target words from a free pick-place sentence (best effort)."""
    s = _clean(sentence)
    m = re.search(r"(?:pick(?: up)?|take|grab|get|move|put|place|lift)\s+(?:up\s+)?(?:the\s+|a\s+)?(.+?)"
                  r"(?:\s+(?:from|out of|off)\s+(?:the\s+)?(.+?))?"
                  r"(?:\s+(?:and\s+)?(?:place|put|set|move|drop|insert)?\s*(?:it\s+|them\s+)?"
                  r"(?:in|into|inside|on|onto|under|to|in front of)\s+(?:the\s+|a\s+)?(.+))?$", s)
    if not m:
        return None, None, None
    return m.group(1), m.group(2), m.group(3)


def pick_sentence(skill: str, obj: str | None, src: str | None, tgt: str | None, categories=None) -> str:
    from policy.hexashell_tool.canon import canonicalize
    if skill == "CoffeeSetupMug" and (not tgt or re.search(r"coffee|dispenser|machine", tgt)):
        o = _clean(obj) or "mug"
        return f"Pick the {o} from the {_clean(src) or 'counter'} and place it under the coffee machine dispenser."
    o = _clean(obj) or "object"
    cats = [c.replace("_", " ") for c in (categories or []) if c]
    # keep the agent's phrase when it already holds a scene category ("smaller bowl" stays, size matters)
    if cats and not any(set(_words(c)) <= set(_words(o)) for c in cats):
        o = canonicalize(o, cats) or o
    # the skill's own source and target when the agent gave none (the training template's words)
    tmpl = {"PickPlaceCounterToCabinet": ("counter", "cabinet"), "PickPlaceCounterToStove": ("plate", "pan"),
            "PickPlaceDrawerToCounter": ("drawer", "counter"), "PickPlaceSinkToCounter": ("sink", "plate"),
            "PickPlaceToasterToCounter": ("toaster", "plate"), "CoffeeSetupMug": ("counter", "coffee machine")}
    s0, t0 = tmpl.get(skill, ("counter", "counter"))
    s, t = _clean(src) or s0, _clean(tgt) or t0
    if s == t:                                   # "place the lettuce in the sink": it comes from the counter
        s = "counter"
    if t == "plate" and skill == "PickPlaceSinkToCounter":
        return f"Pick the {o} from the {s} and place it on the plate located on the counter."
    prep = "in" if set(_words(t)) & IN_WORDS else "on"
    return f"Pick the {o} from the {s} and place it {prep} the {t}."


def canonical_sentence(skill: str, sentence: str, obj: str | None = None, src: str | None = None,
                       tgt: str | None = None, categories=None) -> str:
    """The agent's sentence (and, for pick skills, its object/source/target words) on the skill's training
    wording. Unknown skill: the sentence unchanged."""
    cands = sentences().get(skill)
    if not cands:
        return sentence
    if skill in PICK_SKILLS and skill != "PickPlaceToasterToCounter":
        o, s, t = _pick_parts(sentence)
        return pick_sentence(skill, obj or o, src or s, tgt or t, categories)
    if skill == "NavigateKitchen":
        return _navigate(sentence, cands)
    out = _on_off(sentence, _nearest(sentence, cands))
    if skill in APPLIANCE_SKILLS:
        out = _appliance(sentence, out)
    return out


# skills the library uses on more than one appliance (SKILLS in composite_agent.py): keep the agent's appliance
APPLIANCE_SKILLS = {"TurnOnMicrowave", "CloseToasterOvenDoor"}
APPLIANCES = ["coffee machine", "toaster oven", "microwave", "dishwasher", "oven", "fridge", "kettle"]


def _appliance(agent: str, chosen: str) -> str:
    a = " ".join(_words(agent))
    said = next((x for x in APPLIANCES if x in a), None)
    have = next((x for x in APPLIANCES if x in chosen.lower()), None)
    if said and have and said != have:
        return re.sub(have, said, chosen, flags=re.I)
    return chosen


def _navigate(agent: str, cands: list[str]) -> str:
    a = set(_words(agent)) - {"navigate", "go", "drive", "move", "walk", "to", "toward", "towards"}
    best = _nearest(agent, cands)
    if set(_words(best)) & a - {"navigate"}:
        return best
    m = re.search(r"\b(?:to|toward|towards)\s+(?:the\s+)?(.+)$", _clean(agent))
    return f"Navigate to the {m.group(1)}." if m else agent
