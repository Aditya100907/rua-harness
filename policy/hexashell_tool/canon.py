"""run_skill-side canonicalizer (fix (b) for agent wording).

The agent (Qwen) names things its own way ("left drawer handle", "start button", "cupboard"); the
policy was trained on one name per task part (rua_harness.command.ATOMIC_SEEN) and on the object
categories of its training scenes. With an exact point, the wording alone cut OpenDrawer from
37/50 to 0 to 21/50 (docs/research_journal.md, Nov 28). This maps the agent's word onto the task's
training vocabulary before the structured text is built.

Inputs are words only: the agent's name, the task, and optionally the scene's object category list
(the categories in the episode metadata, as the training labels record them). It never reads
positions or any other simulator state. If nothing in the vocabulary is close enough, the agent's
word is kept.
"""
from __future__ import annotations

import difflib
import re

from policy.paraphrase import OBJECT_VARIANTS, TARGET_VARIANTS

STOP = {"the", "a", "an", "of", "on", "in", "into", "inside", "to", "from", "this", "that", "its", "it", "one",
        "please", "object"}
SIDE = {"left", "right", "top", "bottom", "upper", "lower", "front", "back", "middle", "center", "centre",
        "near", "nearest", "closest", "far", "first", "second", "third", "big", "small", "open", "closed"}
PART = {"handle", "pull", "knob", "button", "lever", "switch", "door", "lid", "front", "surface", "shelf",
        "tray", "area", "top"}
SYNONYMS = {"cupboard": "cabinet", "cupboards": "cabinet", "refrigerator": "fridge", "tap": "faucet",
            "countertop": "counter", "worktop": "counter", "maker": "machine", "dish": "plate",
            "skillet": "pan", "frypan": "pan", "oven": "oven", "burner": "stove", "hob": "stove",
            "cooktop": "stove", "dishwashing": "dishwasher", "mug": "mug", "cup": "cup"}


def singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokens(s: str) -> list[str]:
    ws = re.sub(r"[^a-z0-9 ]+", " ", str(s).lower().replace("_", " ")).split()
    return [SYNONYMS.get(singular(w), singular(w)) for w in ws if w not in STOP]


def _norm(s: str) -> str:
    return " ".join(tokens(s))


def _score(name_toks: list[str], cand: str) -> float:
    c = tokens(cand)
    if not c:
        return 0.0
    # side and part words the candidate does not have carry no identity ("left drawer handle" -> drawer)
    core = [w for w in name_toks if w in c or not (w in SIDE or w in PART)]
    if not core:
        return 0.0
    cover = len(set(core) & set(c)) / len(set(c))
    extra = len(set(core) - set(c)) / len(set(core))
    ratio = difflib.SequenceMatcher(None, " ".join(core), " ".join(c)).ratio()
    return 0.6 * cover + 0.3 * ratio - 0.2 * extra


def task_vocab(task: str, role: str = "object", scene_categories=None) -> list[str]:
    """Names the policy was trained on for this task and role. Pick-style tasks: the object is one of the
    scene's categories (if given), else the task's example object."""
    from rua_harness.command import ATOMIC_SEEN
    from policy.paths import source_task
    t = ATOMIC_SEEN.get(source_task(task), {})
    names = [t[role]] if t.get(role) else []
    pick = t.get("skill") in ("pick_place", "insert")
    if role == "object" and pick and scene_categories:
        names = [c.replace("_", " ") for c in scene_categories if c] or names
    return list(dict.fromkeys(names))


def canonicalize(name: str | None, vocab: list[str], threshold: float = 0.5) -> str | None:
    """The vocabulary name closest to `name`, or `name` unchanged if none scores `threshold` or more."""
    if not name or not vocab:
        return name
    n = _norm(name)
    for v in vocab:                                       # exact after normalization
        if _norm(v) == n:
            return v
    for v in vocab:                                       # a known paraphrase of a vocabulary name
        alts = OBJECT_VARIANTS.get(v, []) + TARGET_VARIANTS.get(v, [])
        if n in {_norm(a) for a in alts}:
            return v
    nt = tokens(name)
    best, bs = None, -1.0
    for v in vocab:
        s = _score(nt, v)
        for a in OBJECT_VARIANTS.get(v, []) + TARGET_VARIANTS.get(v, []):
            s = max(s, _score(nt, a) - 0.05)
        if s > bs:
            best, bs = v, s
    return best if bs >= threshold else name


def canonicalize_command(cmd, task: str, scene_categories=None):
    """A copy of `cmd` (rua_harness.command.Command) with object and target names on the task's vocabulary."""
    from dataclasses import replace
    from rua_harness.command import Ref
    out = replace(cmd)
    for role in ("object", "target"):
        r = getattr(cmd, role)
        if r is not None:
            new = canonicalize(r.name, task_vocab(task, role, scene_categories))
            setattr(out, role, Ref(new, r.point))
    return out
