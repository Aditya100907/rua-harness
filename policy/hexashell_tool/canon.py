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


# Sentence checkpoints read RoboCasa's own instruction. Most training sentences are to_sentence of the training
# names; these differ. OpenDrawer's carries a side ("Open the left drawer."), so the agent's side word is kept.
SIDED = {"drawer"}
SIDE_WORDS = ("left", "right")
TRAINING_SENTENCE = {"TurnOnMicrowave": "Press the start button on the microwave."}


def side_word(name: str | None) -> str | None:
    """'left' or 'right' if the agent's own name has one (the first), else None."""
    for w in re.sub(r"[^a-z ]+", " ", str(name or "").lower()).split():
        if w in SIDE_WORDS:
            return w
    return None


def canonical_source(source: str | None, skill: str, task: str) -> str | None:
    """The agent's source on the task's vocabulary; the task's own source if the agent gave none for its skill."""
    from rua_harness.command import ATOMIC_SEEN
    from policy.paths import source_task
    t = ATOMIC_SEEN.get(source_task(task), {})
    if not source:
        return t.get("source") if t.get("skill") == skill else source
    return canonicalize(source, task_vocab(task, "source"))


def training_sentence(cmd, task: str, agent_object_name: str | None = None) -> str:
    """The sentence for a sentence checkpoint, built like the training instructions from a canonicalized
    command. The agent's left/right is kept for sided fixtures ("left drawer handle" -> "Open the left drawer.")."""
    from dataclasses import replace
    from rua_harness.command import ATOMIC_SEEN, Ref, to_sentence
    from policy.paths import source_task
    t = source_task(task)
    tmpl = ATOMIC_SEEN.get(t, {})
    if (t in TRAINING_SENTENCE and cmd.skill == tmpl.get("skill") and cmd.object is not None
            and cmd.object.name == tmpl.get("object")):
        return TRAINING_SENTENCE[t]
    if cmd.object is not None and cmd.object.name in SIDED:
        s = side_word(agent_object_name)
        if s:
            cmd = replace(cmd, object=Ref(f"{s} {cmd.object.name}", cmd.object.point))
    return to_sentence(cmd)


def canonical_direction(direction: str | None, skill: str, task: str) -> str | None:
    """Drop a direction the task's training text never has for this skill ("press ... direction on" for the
    microwave button; its training text is "skill press object microwave start button"). Otherwise keep it."""
    from rua_harness.command import ATOMIC_SEEN
    from policy.paths import source_task
    t = ATOMIC_SEEN.get(source_task(task), {})
    if t.get("skill") == skill and not t.get("direction"):
        return None
    return direction


def canonicalize_agent_command(cmd, task: str, scene_categories=None):
    """Everything the agent wrote, on the task's training words: object and target names, source, direction.
    Points and skill are the agent's. Words only (plus the scene's category list for pick objects)."""
    from dataclasses import replace
    out = canonicalize_command(cmd, task, scene_categories)
    return replace(out, source=canonical_source(cmd.source, cmd.skill, task),
                   direction=canonical_direction(cmd.direction, cmd.skill, task))
