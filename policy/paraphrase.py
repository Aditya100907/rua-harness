"""Training-time paraphrase augmentation for the text the policy reads (fix (a) for agent wording).

Problem (docs/research_journal.md, Nov 28 "Agent wording"): with an exact point, changing only the object
name in the structured command ("drawer" -> "drawer handle", "right drawer", "left drawer handle") cut
OpenDrawer success from 37/50 to 17, 21 and 0. Training only ever saw one wording per object.

This module gives each training text a finite, deterministic set of variants:
  structured text (kv_text): the object and target names become synonyms, "X handle", side words
                             ("left X") taken from the episode's own instruction, articles and plurals.
  sentence:                  the episode's instruction under a few templates ("Please ...", no period,
                             lower case, "Can you ...?") and with the same name swaps inside it.
The set is finite so DEM's frozen language encoder can cache every variant before training
(CommandDataset.instructions). Side words come only from the episode instruction, which the
policy already reads in the sentence format, never from simulator state.

Tables here are also the synonym table of the run_skill canonicalizer (policy/hexashell_tool/canon.py).
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

# canonical fixture / part names (rua_harness.command.ATOMIC_SEEN) -> other ways to say them
OBJECT_VARIANTS: dict[str, list[str]] = {
    "drawer": ["drawer handle", "drawer pull", "handle of the drawer", "kitchen drawer", "drawers"],
    "cabinet door": ["cabinet", "cabinet door handle", "cabinet handle", "cupboard door", "cabinet doors"],
    "fridge door": ["fridge", "refrigerator door", "fridge door handle", "fridge handle"],
    "toaster oven door": ["toaster oven", "oven door", "toaster oven door handle", "toaster oven handle"],
    "blender lid": ["blender", "lid", "lid of the blender", "blender top"],
    "stand mixer head": ["stand mixer", "mixer head", "mixer", "head of the stand mixer"],
    "top dishwasher rack": ["dishwasher rack", "top rack", "upper dishwasher rack", "rack"],
    "microwave start button": ["start button", "microwave button", "start button on the microwave", "microwave",
                               "button"],
    "kettle lever": ["kettle switch", "electric kettle lever", "lever", "kettle"],
    "front left stove knob": ["stove knob", "knob", "front left knob", "front left burner knob", "burner knob"],
    "faucet handle": ["faucet", "sink faucet", "tap", "faucet lever"],
}
TARGET_VARIANTS: dict[str, list[str]] = {
    "cabinet": ["cupboard", "cabinet shelf", "inside the cabinet", "open cabinet"],
    "pan on stove": ["pan", "frying pan", "pan on the stove", "stove"],
    "plate on counter": ["plate", "plate on the counter", "dish"],
    "counter": ["countertop", "kitchen counter"],
    "coffee machine": ["coffee maker", "espresso machine", "coffee machine tray"],
    "dishwasher": ["dish washer"],
}
SIDES = ("left", "right")
PART_WORDS = ("handle", "button", "knob", "lever", "lid", "rack", "head", "door", "pull", "switch")
CAP = 32                       # at most this many variants per base text (plus the original)


def pluralize(name: str) -> str:
    words = name.split()
    w = words[-1]
    if w.endswith(("s", "x", "ch", "sh", "z")):
        w = w + "es"
    elif w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        w = w[:-1] + "ies"
    else:
        w = w + "s"
    return " ".join(words[:-1] + [w])


def scene_side(lang: str) -> str | None:
    """"left" or "right" if the episode's instruction says it ("Open the left drawer."), else None."""
    found = [s for s in SIDES if re.search(rf"\b{s}\b", (lang or "").lower())]
    return found[0] if len(found) == 1 else None


def name_variants(name: str, role: str = "object", lang: str = "", articles: bool = True) -> list[str]:
    """Other ways to say `name` (the original first). Fixture names get synonyms, "X handle" and side
    words consistent with the instruction; any name gets "the X", "a X" and a plural."""
    if not name:
        return [name]
    table = OBJECT_VARIANTS if role == "object" else TARGET_VARIANTS
    out = [name] + list(table.get(name, []))
    if role == "object" and name in OBJECT_VARIANTS:
        part = name.split()[-1] in PART_WORDS
        if not part:
            out.append(f"{name} handle")
        side = scene_side(lang)
        if side and not any(w in SIDES for w in name.split()):
            out += [f"{side} {name}"] + ([] if part else [f"{side} {name} handle"])
    else:
        out.append(pluralize(name))
    if articles:
        out += [f"the {name}", ("an " if name[0] in "aeiou" else "a ") + name]
    seen, res = set(), []
    for v in out:
        if v and v not in seen:
            seen.add(v)
            res.append(v)
    return res


def _cap(base: str, singles: list[str], combos: list[str], cap: int = CAP) -> list[str]:
    """All single changes first, then a fixed (hash-seeded) sample of combined changes, up to `cap`."""
    out = list(dict.fromkeys(s for s in singles if s != base))[:cap]
    rest = [c for c in dict.fromkeys(combos) if c != base and c not in out]
    if rest and len(out) < cap:
        seed = int(hashlib.md5(base.encode()).hexdigest()[:8], 16)
        idx = np.random.default_rng(seed).permutation(len(rest))[:cap - len(out)]
        out += [rest[i] for i in sorted(idx)]
    return out


def kv_variants(lb: dict, cap: int = CAP) -> list[str]:
    """Variant structured texts for one label (policy/label_commands.py), the label's own text excluded."""
    from rua_harness.command import Command, Ref, to_policy_text
    c = lb["command"]
    lang = lb.get("lang", "")
    on = (c.get("object") or {}).get("name")
    tn = (c.get("target") or {}).get("name")
    ovs = name_variants(on, "object", lang) if on else [None]
    tvs = name_variants(tn, "target", lang) if tn else [None]

    def text(o, t):
        return to_policy_text(Command(skill=c["skill"], object=Ref(o) if o else None, target=Ref(t) if t else None,
                                      source=c.get("source"), direction=c.get("direction")))
    base = text(on, tn)
    singles = [text(o, tn) for o in ovs] + [text(on, t) for t in tvs]
    combos = [text(o, t) for o in ovs for t in tvs]
    return _cap(base, singles, combos, cap)


TEMPLATES = (
    lambda s: s,
    lambda s: s.rstrip("."),
    lambda s: "Please " + s[:1].lower() + s[1:],
    lambda s: s.lower().rstrip("."),
    lambda s: "Can you " + s[:1].lower() + s[1:].rstrip(".") + "?",
    lambda s: "Now " + s[:1].lower() + s[1:],
)


def _swap(lang: str, name: str, new: str) -> str:
    i = lang.lower().find(name.lower())
    return lang if i < 0 or not name else lang[:i] + new + lang[i + len(name):]


def sentence_names(lb: dict) -> tuple[str | None, str | None]:
    """The object and target words as they appear in the episode's instruction (or None)."""
    lang = (lb.get("lang") or "").lower()
    c = lb.get("command") or {}
    on = (c.get("object") or {}).get("name") or lb.get("object_cat") or ""
    tn = (c.get("target") or {}).get("name") or ""
    o = on if on and on.lower() in lang else None
    if o is None:                         # e.g. "microwave start button" vs "Press the start button on ..."
        o = next((v for v in OBJECT_VARIANTS.get(on, []) if re.search(rf"\b{re.escape(v)}\b", lang)), None)
    t = tn if tn and tn.lower() in lang else None
    if t is None and tn:
        t = next((v for v in TARGET_VARIANTS.get(tn, []) if re.search(rf"\b{re.escape(v)}\b", lang)), None)
    return o, t


def _clean(s: str) -> bool:
    """Reject sentence rewrites that read badly: a doubled word ("right right drawer"), a repeated phrase
    ("on the microwave on the microwave") or "in the inside the"."""
    w = re.sub(r"[^a-z ]", " ", s.lower()).split()
    if any(a == b for a, b in zip(w, w[1:])):
        return False
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    if len(tri) != len(set(tri)):
        return False
    return "the inside" not in " ".join(w)


def sentence_variants(lb: dict, cap: int = CAP) -> list[str]:
    """Variant instructions for one label: templates and name swaps inside the episode's own sentence."""
    lang = lb.get("lang") or ""
    if not lang:
        return []
    o, t = sentence_names(lb)
    canon = (lb.get("command") or {}).get("object", {}) or {}
    on = canon.get("name") or o
    ovs = [o] + [v for v in name_variants(on, "object", lang, articles=False) if v != o] if o else [None]
    tc = ((lb.get("command") or {}).get("target") or {}).get("name") or t
    tvs = [t] + [v for v in name_variants(tc, "target", lang, articles=False) if v != t] if t else [None]

    def swap(ov, tv):
        s = lang
        if o and ov and ov != o:
            s = _swap(s, o, ov)
        if t and tv and tv != t:
            s = _swap(s, t, tv)
        return s
    singles = [f(lang) for f in TEMPLATES] + [swap(ov, t) for ov in ovs] + [swap(o, tv) for tv in tvs]
    combos = [f(swap(ov, tv)) for f in TEMPLATES for ov in ovs for tv in tvs]
    return _cap(lang, [x for x in singles if _clean(x)], [x for x in combos if _clean(x)], cap)


def variants(lb: dict, fmt: str, cap: int = CAP) -> list[str]:
    return sentence_variants(lb, cap) if fmt == "sentence" else kv_variants(lb, cap)


def augment(text: str, options: list[str], p: float, rng: np.random.Generator) -> str:
    """With probability p, one of `options` (uniform); else `text`."""
    if options and p > 0 and rng.random() < p:
        return options[int(rng.integers(len(options)))]
    return text
