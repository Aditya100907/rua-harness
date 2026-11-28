"""Held-out object split for the pick-and-place tasks (F5). Version 1 below; version 2 at the end.

VERSION 1 IS LEAKY (Adi, Nov 28): its held-out objects still appear in the other tasks' training scenes,
and near-identical categories stay in training. Results on it are labelled "rough (leaky split v1)".

Held-out categories are drawn with a fixed seed from the task's target-object
categories (`ep_meta` object `obj`, via the hindsight labels). A demo goes to
training only if no object in its scene (target or distractor) is held out, so
no held-out object appears in any training episode. Demos whose target object is
held out form the held-out evaluation pool, split in half: `val` (for choosing and
tuning) and `test` (locked: score only for results going into the paper, and log
each use in docs/heldout_split.md).

Evaluation on held-out objects replays those demos' initial scenes
(`policy/eval.py --demo-scenes <json> --demo-split val|test`).

    python -m policy.heldout --tasks PickPlaceCounterToCabinet --frac 0.15
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy import paths
from policy.label_commands import load_labels


def make_split(task: str, labels_dir: Path, frac: float = 0.15, seed: int = 0) -> dict:
    labels = load_labels(task, labels_dir)
    cats = sorted({lb["object_cat"] for lb in labels if lb["object_cat"]})
    rng = np.random.default_rng(seed)
    held = sorted(rng.choice(cats, size=max(1, int(round(frac * len(cats)))), replace=False).tolist())
    held_raw = {c.replace(" ", "_") for c in held}
    train, pool, dropped = [], [], []
    for lb in labels:
        scene = set(lb["objects"].values())
        if lb["object_cat"] in held:
            pool.append(lb["episode"])
        elif scene & held_raw:
            dropped.append(lb["episode"])        # a held-out object appears as a distractor
        else:
            train.append(lb["episode"])
    pool = sorted(pool)
    perm = np.random.default_rng(seed + 1).permutation(len(pool))
    val = sorted(pool[i] for i in perm[: len(pool) // 2])
    test = sorted(pool[i] for i in perm[len(pool) // 2:])
    # check: no held-out category anywhere in a training scene
    by_ep = {lb["episode"]: lb for lb in labels}
    leaks = [e for e in train if set(by_ep[e]["objects"].values()) & held_raw]
    assert not leaks, leaks
    return {"task": task, "seed": seed, "frac": frac, "n_categories": len(cats), "heldout_categories": held,
            "train": train, "val": val, "test": test, "dropped_distractor": dropped,
            "counts": {"train": len(train), "val": len(val), "test": len(test), "dropped": len(dropped),
                       "total": len(labels)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["PickPlaceCounterToCabinet"])
    ap.add_argument("--frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--all-tasks-train", nargs="*", default=None,
                    help="also list these non-pick tasks with all their episodes in the training file")
    args = ap.parse_args()
    ld = Path(args.labels) if args.labels else paths.frames_base().parent / "labels"
    out = Path(args.out) if args.out else paths.frames_base().parent / "splits"
    out.mkdir(parents=True, exist_ok=True)
    train_eps, val, test = {}, {}, {}
    for t in args.tasks:
        s = make_split(t, ld, args.frac, args.seed)
        (out / f"heldout_{t}.json").write_text(json.dumps(s, indent=1))
        train_eps[t], val[t], test[t] = s["train"], s["val"], s["test"]
        print(t, s["counts"], "held out:", ", ".join(s["heldout_categories"]))
    for t in args.all_tasks_train or []:
        from policy.extract_frames import episode_lengths
        train_eps[t] = list(range(len(episode_lengths(paths.task_dir(t)))))
    (out / "objsplit_train.json").write_text(json.dumps(train_eps))
    (out / "objsplit_val.json").write_text(json.dumps(val))
    (out / "objsplit_test.json").write_text(json.dumps(test))
    print("wrote", out)


# ======================================================================================================
# Version 2 (Nov 28): one held-out set over every task's scenes, near-twins out, familiar-object test
# scenes out. Rules and counts: docs/heldout_split.md.
#   python -m policy.heldout v2-catalog                       every task's scene objects, from ep_meta
#   python -m policy.heldout v2-positions --task T --chunk C   frame-0 object positions (pick-like tasks)
#   python -m policy.heldout v2-build                         the split files (objsplit2_*.json)
# ======================================================================================================
import difflib
import gzip
import re

V2_TASKS = list(paths.ATOMIC_SEEN)                    # the 18 tasks; the 3 smoke tasks are among them
V2_FRAC, V2_SEED, V2_RADIUS_M, V2_MINUS = 0.20, 0, 0.10, 50
STOPWORDS = {"and", "with", "of", "non", "electric", "wide", "opening"}
# Hand-made near-twin sets: synonyms and look-alikes that name rules miss.
SYNONYMS = [
    {"bottled_water", "water_bottle"}, {"can", "canned_food"}, {"mug", "cup", "coffee_cup"},
    {"hot_dog", "hotdog_bun"}, {"lemon", "lime"}, {"orange", "tangerine"},
    {"juice", "boxed_drink", "lemonade"}, {"jam", "jar"}, {"bread", "baguette", "sandwich_bread"},
    {"pan", "saucepan"}, {"pot", "saucepan"}, {"ketchup", "mustard", "mayonnaise", "condiment_bottle"},
    {"canola_oil", "olive_oil_bottle", "vinegar", "oil_and_vinegar_bottle"},
    {"paprika", "turmeric", "cinnamon"}, {"yogurt", "jello_cup"}, {"cookie_dough_ball", "dumpling"},
]
MAX_TARGET_SHARE = 0.5    # a category (or near-twin) in more than this share of one task's scenes stays in
BUNDLE_MAX_SHARE = 0.4    # bundle decor in more than this share of a smoke task's demos: its contents stay in
NARROW_GROUP = 4          # a RoboCasa object group with at most this many categories makes its members twins


def is_pick_like(task: str) -> bool:
    return paths.source_task(task).startswith("PickPlace") or task == "CoffeeSetupMug"


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def _tokens(cat: str) -> set[str]:
    return {_stem(t) for t in cat.lower().replace(" ", "_").split("_") if t and t not in STOPWORDS}


def twin_reason(a: str, b: str, groups: dict[str, set[str]] | None = None,
                models: dict[str, set[str]] | None = None) -> str:
    """Why categories `a` and `b` count as near-twins ('' if they do not). Order of checks = priority."""
    if a == b:
        return ""
    ta, tb = _tokens(a), _tokens(b)
    if ta and tb and (ta <= tb or tb <= ta):
        return "name contains the other"
    if "_" in a + b and _stem(a.split("_")[-1]) == _stem(b.split("_")[-1]):
        return "same head noun"
    if any(a in s and b in s for s in SYNONYMS):
        return "synonym or look-alike"
    if difflib.SequenceMatcher(None, a.replace("_", " "), b.replace("_", " ")).ratio() >= 0.8:
        return "similar name"
    if models and models.get(a, set()) & models.get(b, set()):
        return "shares a mesh"
    if groups:
        for g, members in groups.items():
            if a in members and b in members and len(members) <= NARROW_GROUP:
                return f"narrow RoboCasa group {g}"
    return ""


def near_twins(held: list[str], vocab: set[str], groups=None, models=None) -> dict[str, dict[str, str]]:
    """{held category: {twin category: reason}} over `vocab`, one hop (no transitive closure)."""
    return {h: {c: r for c in sorted(vocab) if c not in held and (r := twin_reason(h, c, groups, models))}
            for h in held}


def robocasa_groups() -> dict[str, set[str]]:
    from robocasa.models.objects.kitchen_objects import OBJ_GROUPS
    return {g: set(m) for g, m in OBJ_GROUPS.items() if g != "all" and len(m) > 1}


def _cat_of(cfg: dict) -> tuple[str, str]:
    info = cfg.get("info") or {}
    mj = info.get("mjcf_path") or ""
    parts = Path(mj).parts
    cat = info.get("cat") or (parts[-3] if len(parts) >= 3 else "")
    model = "/".join(parts[-4:-1]) if len(parts) >= 4 else ""       # registry/cat/model
    return cat, model


def scene_objects(ep_meta: dict) -> list[dict]:
    """Every object in a demo's scene: target, distractors, container contents (ep_meta object_cfgs)."""
    cfgs = ep_meta.get("object_cfgs") or []
    if isinstance(cfgs, str):
        import ast
        cfgs = ast.literal_eval(cfgs)
    out = []
    for c in cfgs:
        if not isinstance(c, dict):
            continue
        cat, model = _cat_of(c)
        out.append({"name": c.get("name", ""), "cat": cat, "model": model})
    return out


ZOO_RE = re.compile(r"/objects/(objaverse|lightwheel|aigen_objs|aigen|sketchfab)/([A-Za-z0-9_]+)/([A-Za-z0-9_.-]+)/")


def decor_objects(xml: str, objects: list[dict]) -> list[dict]:
    """Object-zoo meshes in the scene's model XML that are not object_cfgs objects: kitchen decor and clutter
    (accessory fixtures such as spice jars, shakers, glass cups, placed in every kitchen)."""
    own = {o["model"] for o in objects}
    seen = sorted({m.groups() for m in ZOO_RE.finditer(xml)})
    return [{"name": "decor", "cat": c, "model": f"{r}/{c}/{m}", "decor": True}
            for r, c, m in seen if f"{r}/{c}/{m}" not in own]


def catalog_task(task: str) -> list[dict]:
    from policy.extract_frames import episode_lengths
    ds = paths.task_dir(task)
    rows = []
    for ep in range(len(episode_lengths(ds))):
        d = ds / "extras" / f"episode_{ep:06d}"
        with open(d / "ep_meta.json") as f:
            objs = scene_objects(json.load(f))
        with gzip.open(d / "model.xml.gz", "rt") as f:
            objs += decor_objects(f.read(), objs)
        rows.append({"episode": ep, "objects": objs})
    return rows


def frame0_positions(task: str, eps: list[int]) -> dict[int, dict[str, list[float]]]:
    """{episode: {object name: frame-0 position in the robot base frame}} (simulator reset per demo)."""
    from policy import sim
    from policy.label_commands import world_to_base
    ds = paths.task_dir(task)
    env = sim.make_env(ds, cams=None)
    out = {}
    for ep in eps:
        obs = sim.reset_to_episode(env, ds, ep)
        s0 = sim.state16(obs)
        b = lambda p: [round(float(v), 4) for v in world_to_base(p, s0)]  # noqa: E731
        out[ep] = {n: b(env.sim.data.body_xpos[i]) for n, i in env.obj_body_id.items()}
        for name, fx in getattr(env, "fixtures", {}).items():   # decor: accessory fixtures from the object zoo
            m = ZOO_RE.search(str(getattr(fx, "file", "")).replace("\\", "/"))
            if not m:
                continue
            try:
                p = env.sim.data.body_xpos[env.sim.model.body_name2id(fx.root_body)]
            except Exception:
                p = fx.pos
            out[ep][f"fx:{name}|{m.group(2)}"] = b(p)
    env.close()
    return out


def _pos_cat(name: str, by_name: dict[str, str]) -> str:
    return name.split("|", 1)[1] if name.startswith("fx:") else by_name.get(name, "")


def bundle_contents(groups: dict[str, set[str]] | None = None) -> dict[str, set[str]]:
    """Decor meshes that bundle items (their model has 'Prop' parts): what they may show, conservatively."""
    g = groups if groups is not None else robocasa_groups()
    fruit, utensil, tool = g.get("fruit", set()), g.get("utensil", set()), g.get("tool", set())
    return {"fruit_bowl": set(fruit) | {"lemon", "lime", "lemon_wedge", "avocado"},
            "utensil_set": set(utensil), "utensil_rack": set(utensil) | set(tool),
            "knife_block": {"knife", "scissors"}}


def bundle_rules(catalogs: dict[str, list[dict]], contents: dict[str, set[str]],
                 tasks: list[str] | None = None, max_share: float = BUNDLE_MAX_SHARE):
    """Per bundle: if it is in more than `max_share` of some smoke task's demos, its contents are not
    held-out candidates (dropping every scene with it would cost too much data); otherwise its contents count
    as objects of every scene that has it. Returns (implied {bundle: contents}, excluded {cat: reason}, shares)."""
    tasks = [t for t in (tasks or paths.SMOKE_TASKS) if t in catalogs] or list(catalogs)
    implied, excluded, shares = {}, {}, {}
    for b, cont in contents.items():
        sh = max(sum(1 for r in catalogs[t] if any(o["cat"] == b for o in r["objects"])) / max(1, len(catalogs[t]))
                 for t in tasks)
        shares[b] = round(sh, 3)
        if sh > max_share:
            for c in sorted(cont):
                excluded.setdefault(c, f"may show inside decor {b} (in {100 * sh:.0f}% of a smoke task's scenes)")
        elif sh > 0:
            implied[b] = set(cont)
    return implied, excluded, shares


def candidates(catalogs: dict[str, list[dict]], groups=None, models=None,
               excluded: dict[str, str] | None = None) -> tuple[list[str], dict[str, str]]:
    """Held-out candidates: pick-like targets ('obj') that never appear as kitchen decor and have no
    near-twin that does (decor is in nearly every scene, so such a category can never be unseen), and that
    are not (nor have a near-twin) in more than MAX_TARGET_SHARE of one task's scenes.
    Returns (candidates, {rejected category: reason})."""
    tg = sorted({o["cat"] for t, rows in catalogs.items() if is_pick_like(t)
                 for r in rows for o in r["objects"] if o["name"] == "obj" and o["cat"]})
    decor = {o["cat"] for rows in catalogs.values() for r in rows for o in r["objects"] if o.get("decor")}
    share = {}                       # largest share of one task's demos whose scene has c (decor aside)
    for t, rows in catalogs.items():
        for r in rows:
            for c in {o["cat"] for o in r["objects"] if not o.get("decor") and o["cat"]}:
                share.setdefault(c, {}).setdefault(t, 0)
                share[c][t] += 1
    share = {c: max(n / len(catalogs[t]) for t, n in d.items()) for c, d in share.items()}
    keep, rej = [], {}
    for c in tg:
        if share.get(c, 0.0) > MAX_TARGET_SHARE:
            rej[c] = f"in {100 * share[c]:.0f}% of one task's scenes (holding it out empties the task)"
            continue
        dom = [d for d, v in sorted(share.items()) if v > MAX_TARGET_SHARE and twin_reason(c, d, groups, models)]
        if dom:
            rej[c] = f"near-twin of {dom[0]}, in {100 * share[dom[0]]:.0f}% of one task's scenes"
            continue
        if c in decor:
            rej[c] = "appears as kitchen decor"
            continue
        if excluded and c in excluded:
            rej[c] = excluded[c]
            continue
        tx = [d for d in sorted(excluded or {}) if twin_reason(c, d, groups, models)]
        if tx:
            rej[c] = f"near-twin of {tx[0]}, which " + excluded[tx[0]]
            continue
        tw = [d for d in sorted(decor) if twin_reason(c, d, groups, models)]
        if tw:
            rej[c] = f"near-twin of decor {tw[0]}"
            continue
        keep.append(c)
    return keep, rej


def choose_heldout(catalogs: dict[str, list[dict]], frac: float = V2_FRAC, seed: int = V2_SEED,
                   groups=None, models=None, excluded: dict[str, str] | None = None) -> list[str]:
    """Draw the held-out categories from the candidates (fraction `frac` of them), fixed seed."""
    cands, _ = candidates(catalogs, groups, models, excluded)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(cands, size=max(1, int(round(frac * len(cands)))), replace=False).tolist())


def scene_cats(row: dict, implied: dict[str, set[str]] | None = None) -> set[str]:
    """A scene's categories, plus what its bundle decor may show (`implied`)."""
    cats = {o["cat"] for o in row["objects"]}
    for b, cont in (implied or {}).items():
        if b in cats:
            cats |= cont
    return cats


def build_v2(catalogs: dict[str, list[dict]], positions: dict[str, dict[int, dict[str, list[float]]]],
             held: list[str], twins: dict[str, dict[str, str]], radius: float = V2_RADIUS_M,
             seed: int = V2_SEED, implied: dict[str, set[str]] | None = None) -> dict:
    """The v2 split. Rules (docs/heldout_split.md):
    train: a demo of any task whose scene has no held-out category and no near-twin of one;
    pool: pick-like demos whose target ('obj') is held out;
    pool scene dropped if a familiar object (a category seen in some training scene) lies within `radius`
    of the task's usual target spot (median frame-0 target position, robot base frame, over training
    demos) or of the held-out target's own frame-0 position;
    the rest split in half at random (seed + 1): val and test."""
    banned = set(held) | {c for tw in twins.values() for c in tw}
    train, dropped, pool, lost = {}, {}, {}, {}
    for t, rows in catalogs.items():
        train[t], dropped[t] = [], []
        for r in rows:
            cats = scene_cats(r, implied)
            tgt = next((o["cat"] for o in r["objects"] if o["name"] == "obj"), "")
            if is_pick_like(t) and tgt in held:
                pool.setdefault(t, []).append(r["episode"])
            elif cats & banned:
                dropped[t].append(r["episode"])
            else:
                train[t].append(r["episode"])
        lost[t] = len(rows) - len(train[t])
    familiar = {o["cat"] for t, rows in catalogs.items() for r in rows if r["episode"] in set(train[t])
                for o in r["objects"]}
    assert not familiar & banned
    usual, excluded, val, test = {}, {}, {}, {}
    for t, eps in sorted(pool.items()):
        pos = positions.get(t, {})
        tr = [pos[e]["obj"] for e in train[t] if e in pos and "obj" in pos[e]]
        if not tr:
            raise ValueError(f"no training target positions for {t}")
        spot = np.median(np.asarray(tr), axis=0)
        usual[t] = [round(float(v), 4) for v in spot]
        by_ep = {r["episode"]: r for r in catalogs[t]}
        keep, excl = [], []
        for e in sorted(eps):
            if e not in pos or "obj" not in pos[e]:
                excl.append({"episode": e, "why": "no position"})
                continue
            p_t = np.asarray(pos[e]["obj"])
            names = {o["name"]: o["cat"] for o in by_ep[e]["objects"] if not o.get("decor")}
            why = ""
            for n, p in sorted(pos[e].items()):
                c = _pos_cat(n, names)
                # the target's own support (obj_container, e.g. the plate it starts on) and the task's destination
                # (container, e.g. the pan) are in every scene of the task and are part of the task, not stand-ins
                # for the target: exempt (before Nov 28 16:45 they excluded all 61 PickPlaceCounterToStove scenes)
                if n == "obj" or c not in familiar or n.startswith(("obj_container", "container")):
                    continue
                p = np.asarray(p)
                if np.linalg.norm(p - spot) < radius:
                    why = f"familiar {c} ({n}) within {radius * 100:.0f} cm of the usual spot"
                elif np.linalg.norm(p - p_t) < radius:
                    why = f"familiar {c} ({n}) within {radius * 100:.0f} cm of the target"
                if why:
                    break
            (excl.append({"episode": e, "why": why}) if why else keep.append(e))
        excluded[t] = excl
        perm = np.random.default_rng(seed + 1).permutation(len(keep))
        val[t] = sorted(keep[i] for i in perm[: len(keep) // 2])
        test[t] = sorted(keep[i] for i in perm[len(keep) // 2:])
    # checks: no banned category anywhere in a training scene; train, val, test disjoint
    for t in catalogs:
        by_ep = {r["episode"]: r for r in catalogs[t]}
        assert not any(scene_cats(by_ep[e], implied) & banned for e in train[t]), t
        assert not set(train[t]) & set(val.get(t, []) + test.get(t, [])), t
    counts = {t: {"total": len(catalogs[t]), "train": len(train[t]), "lost": lost[t],
                  "dropped_banned_object": len(dropped[t]), "pool": len(pool.get(t, [])),
                  "pool_excluded": len(excluded.get(t, [])), "val": len(val.get(t, [])),
                  "test": len(test.get(t, []))} for t in catalogs}
    return {"version": 2, "seed": seed, "radius_m": radius, "heldout_categories": held,
            "near_twins": twins, "banned_from_training": sorted(banned), "usual_spot_base": usual,
            "train": train, "val": val, "test": test, "pool_excluded": excluded, "counts": counts}


def minus_last(train: dict[str, list[int]], n_eps: dict[str, int], k: int = V2_MINUS) -> dict[str, list[int]]:
    """The smoke convention (runs/smoke_train_minus50.json): the last k demos of each task stay out."""
    return {t: [e for e in eps if e < n_eps[t] - k] for t, eps in train.items()}


def main_v2(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(prog="policy.heldout")
    ap.add_argument("cmd", choices=["v2-catalog", "v2-positions", "v2-build"])
    ap.add_argument("--tasks", nargs="+", default=V2_TASKS)
    ap.add_argument("--task", default="")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=100)
    ap.add_argument("--frac", type=float, default=V2_FRAC)
    ap.add_argument("--seed", type=int, default=V2_SEED)
    ap.add_argument("--radius", type=float, default=V2_RADIUS_M)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else paths.frames_base().parent / "splits"
    work = out / "v2work"
    work.mkdir(parents=True, exist_ok=True)
    if a.cmd == "v2-catalog":
        cat = {t: catalog_task(t) for t in a.tasks}
        with gzip.open(work / "catalog.json.gz", "wt") as f:
            json.dump(cat, f)
        for t, rows in cat.items():
            n = [len(r["objects"]) for r in rows]
            print(t, len(rows), "demos, objects per scene", min(n), "to", max(n), flush=True)
        return
    if a.cmd == "v2-positions":
        with gzip.open(work / "catalog.json.gz", "rt") as f:
            n = len(json.load(f)[a.task])
        eps = list(range(n))[a.chunk * a.chunk_size:(a.chunk + 1) * a.chunk_size]
        pos = frame0_positions(a.task, eps)
        (work / f"pos_{a.task}.part{a.chunk:03d}.json").write_text(json.dumps(pos))
        print("POSITIONS", a.task, a.chunk, len(pos), flush=True)
        return
    with gzip.open(work / "catalog.json.gz", "rt") as f:
        cat = {t: v for t, v in json.load(f).items() if t in a.tasks}
    positions = {}
    for t in cat:
        if is_pick_like(t):
            parts = sorted(work.glob(f"pos_{t}.part*.json"))
            positions[t] = {int(k): v for p in parts for k, v in json.loads(p.read_text()).items()}
            if not parts:
                del positions[t]          # fine for a task with no held-out targets; build_v2 fails otherwise
                continue
            assert len(positions[t]) == len(cat[t]), (t, len(positions[t]), len(cat[t]))
    vocab = {o["cat"] for rows in cat.values() for r in rows for o in r["objects"] if o["cat"]}
    models: dict[str, set[str]] = {}
    for rows in cat.values():
        for r in rows:
            for o in r["objects"]:
                if o["model"]:
                    models.setdefault(o["cat"], set()).add(o["model"].split("/")[-1].lower())
    groups = robocasa_groups()
    implied, excluded, bshare = bundle_rules(cat, bundle_contents(groups))
    cands, rejected = candidates(cat, groups, models, excluded)
    held = choose_heldout(cat, a.frac, a.seed, groups, models, excluded)
    twins = near_twins(held, vocab, groups, models)
    s = build_v2(cat, positions, held, twins, a.radius, a.seed, implied)
    s["bundle_decor"] = {"share_in_smoke_task": bshare, "implied": {b: sorted(c) for b, c in implied.items()},
                         "contents_not_candidates": sorted(excluded)}
    s["frac"], s["n_categories_seen"] = a.frac, len(vocab)
    s["candidates"], s["rejected_candidates"] = cands, rejected
    s["n_target_categories"] = len({o["cat"] for t, rows in cat.items() if is_pick_like(t)
                                    for r in rows for o in r["objects"] if o["name"] == "obj"})
    (out / "objsplit2_full.json").write_text(json.dumps(s, indent=1))
    n_eps = {t: len(rows) for t, rows in cat.items()}
    (out / "objsplit2_train_all18.json").write_text(json.dumps(s["train"]))
    smoke = minus_last({t: s["train"][t] for t in paths.SMOKE_TASKS if t in s["train"]}, n_eps)
    (out / "objsplit2_train_smoke.json").write_text(json.dumps(smoke))
    (out / "objsplit2_val.json").write_text(json.dumps(s["val"]))
    (out / "objsplit2_test.json").write_text(json.dumps(s["test"]))
    print("held out:", ", ".join(held))
    print("near-twins:", json.dumps(twins))
    print("usual spots:", json.dumps(s["usual_spot_base"]))
    for t, c in s["counts"].items():
        print(t, c, "smoke-train" if t in smoke else "", len(smoke.get(t, [])))
    print("wrote", out)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1].startswith("v2-"):
        main_v2(sys.argv[1:])
    else:
        main()
