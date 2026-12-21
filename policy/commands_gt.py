"""Commands built from simulator ground truth at reset (F6 "perfect commands") and controlled errors (Part N).

Ground truth is used here only to play the role of a perfect agent; the policy
never reads the simulator directly. Text uses the same template and object
names as the training labels (policy/label_commands.py). Points:
  pick-and-place style tasks: grasp = the object's body position, place = the destination
  (cabinet interior centre, pan, plate, coffee receptacle); fixture tasks: grasp = the task's
  part (handle, knob, button, lever) nearest the gripper; NavigateKitchen: place = base goal.
Known mismatch: training labels use the gripper position at grasp and release, not body
origins (docs/labels_notes.md); median gap 2 to 6 cm by task.

Error modes (Part N):
  point_error_cm  shift each present point by this distance in a random direction (N1)
  place_error_cm  shift only the place point by this distance in a random horizontal direction (D21)
  distractor      grasp point on a distractor object instead of the target (N2, F6 check)
  drop            "point" (mask all points), "name" (object name -> "object"), "source" (N3)
  rename          replace the object name with this string (N4)
  referent_clean  D84b (with distractor): the text names the distractor's category too, so text and point agree
                  (the place point is the task's destination, which is the same for the distractor)
  twin            grasp point on the twin of the target (twin scenes from policy/twin_data.py):
                  the counterfactual command, same name, the point on the other copy
"""
from __future__ import annotations

import numpy as np

from policy.label_commands import ep_names
from rua_harness.command import ATOMIC_SEEN, Command, Ref, to_policy_text

PICK_LIKE = ("PickPlace", "CoffeeSetupMug")


def _is_pick(task: str) -> bool:
    return task.startswith(PICK_LIKE)


def perfect_command(env, task: str, rng: np.random.Generator | None = None, point_error_cm: float = 0.0,
                    place_error_cm: float = 0.0,
                    distractor: bool = False, drop: str = "", rename: str = "", twin: bool = False,
                    name_swap: bool = False, canonicalize: bool = False, sentence_rename: bool = False,
                    grasp_shift=None, referent_min_cm: float = 0.0, referent_clean: bool = False,
                    wrong_fixture: bool = False) -> dict:
    from policy.paths import source_task
    from simlib.truth import object_names, object_position, target_part
    task = source_task(task)
    rng = rng or np.random.default_rng(0)
    names = ep_names(env.get_ep_meta())
    tmpl = dict(ATOMIC_SEEN[task])
    cat = names["objects"].get("obj", "").replace("_", " ")
    if cat and _is_pick(task):
        tmpl["object"] = cat
    part = target_part(env, task)
    eef = np.asarray(env._get_observations()["robot0_eef_pos"])
    grasp = place = true_fixture_grasp = None
    info = {"distractor_name": None}
    if task == "NavigateKitchen":
        place = part.pos
    elif _is_pick(task):
        grasp, place = part.object_pos, part.dest_pos
        if distractor:
            others = [n for n in object_names(env) if n != "obj" and not n.startswith(("container", "plate"))]
            if referent_min_cm > 0:     # D84 referent test: only objects at least this far from the target
                others = [n for n in others
                          if np.linalg.norm(object_position(env, n) - grasp) >= referent_min_cm / 100.0]
                # "another graspable on the counter": counter objects first, others only if none
                others = [n for n in others if "counter" in n] or others
            if others:
                d = sorted(others, key=lambda n: np.linalg.norm(object_position(env, n) - grasp))[0]
                grasp = object_position(env, d)
                info["distractor_name"] = d
        if twin:
            from policy.twin_data import twin_position
            grasp = twin_position(env).copy()
            info["distractor_name"] = "twin"
    else:
        pos = part.positions or [part.pos]
        grasp = pos[int(np.argmin([np.linalg.norm(np.asarray(p) - eef) for p in pos]))]
        true_fixture_grasp = grasp
        if distractor and part.fixture_class == "Drawer":
            # D84 referent test: the grasp point on the nearest OTHER drawer's handle
            from simlib.truth import TASK_TARGETS, find_elements
            cands = []
            for nm, fx in getattr(env, "fixtures", {}).items():
                if type(fx).__name__ != "Drawer" or fx.name == part.fixture:
                    continue
                kind, _, hp = find_elements(env, fx.name, TASK_TARGETS[task]["patterns"], {})
                if kind is not None:
                    h = np.mean(hp, 0)
                    cands.append((float(np.linalg.norm(h - np.asarray(grasp))), fx.name, h))
            if cands:
                _, info["distractor_name"], grasp = min(cands, key=lambda c: c[0])
        elif wrong_fixture:
            # ICML item 4 (research 410) wrong object, fixture tasks: the task's part on the nearest OTHER fixture of
            # the same class; if there is none, the nearest other fixture that has the part; else the nearest other
            # fixture's position. Text unchanged. info["wrong_rule"] says which rule applied.
            from simlib.truth import TASK_TARGETS, find_elements
            same, anyk, near = [], [], []
            for nm, fx in getattr(env, "fixtures", {}).items():
                if fx.name == part.fixture:
                    continue
                # not a target: housings (the box an appliance sits in, e.g. micro_housing), walls, floors, accessories
                if any(w in type(fx).__name__ for w in ("Housing", "Wall", "Floor", "Accessory")):
                    continue
                fpos = np.asarray(getattr(fx, "pos", np.full(3, np.nan)), float)
                if np.all(np.isfinite(fpos)):
                    near.append((float(np.linalg.norm(fpos - np.asarray(grasp))), fx.name, fpos, type(fx).__name__))
                try:
                    kind, _, hp = find_elements(env, fx.name, TASK_TARGETS[task]["patterns"], {})
                except Exception:
                    kind = None
                if kind is None:
                    continue
                h = np.mean(hp, 0)
                c = (float(np.linalg.norm(h - np.asarray(grasp))), fx.name, h, type(fx).__name__)
                (same if type(fx).__name__ == part.fixture_class else anyk).append(c)
            for rule, cands in (("same_class", same), ("has_part", anyk), ("nearest_fixture", near)):
                if cands:
                    _, info["distractor_name"], grasp, info["wrong_class"] = min(cands, key=lambda c: c[0])
                    info["wrong_rule"] = rule
                    break
    pts = []
    for p in (grasp, place):
        if p is not None and point_error_cm > 0:
            v = rng.normal(size=3)
            p = np.asarray(p) + point_error_cm / 100.0 * v / np.linalg.norm(v)
        pts.append(None if p is None else np.asarray(p, dtype=np.float64))
    if grasp_shift is not None and pts[0] is not None:     # D79 target-move test: grasp point only, fixed vector
        pts[0] = pts[0] + np.asarray(grasp_shift, dtype=np.float64)
    if place_error_cm > 0 and pts[1] is not None:      # research D21: place point only, horizontal direction
        a = np.random.default_rng(int(rng.integers(1 << 31))).uniform(0, 2 * np.pi)
        pts[1] = pts[1] + place_error_cm / 100.0 * np.array([np.cos(a), np.sin(a), 0.0])
    obj = tmpl.get("object")
    if rename and obj:
        obj = rename
    if name_swap and obj and _is_pick(task):
        # referent test (PROPOSALS P0b): name another object in the scene, keep the point on the true target
        others = [c.replace("_", " ") for n, c in names["objects"].items()
                  if n != "obj" and c and c.replace("_", " ") != obj]
        if others:
            obj = others[0]
            info["swapped_name"] = obj
    if referent_clean and info["distractor_name"] and _is_pick(task) and obj:
        # D84b clean referent test (Adi, Dec 18): name the object the grasp point is on
        cat_b = (names["objects"].get(info["distractor_name"]) or "").replace("_", " ")
        if cat_b:
            obj = cat_b
            info["referent_category"] = cat_b
    tgt = tmpl.get("target")
    if canonicalize:
        # run_skill-side fix (b): map the (agent's) words onto the task's training vocabulary; words and the
        # scene's object category list only (policy/hexashell_tool/canon.py)
        from policy.hexashell_tool.canon import canonicalize as canon, task_vocab
        cats = list(names["objects"].values())
        obj = canon(obj, task_vocab(task, "object", cats)) if obj else obj
        tgt = canon(tgt, task_vocab(task, "target", cats)) if tgt else tgt
        info["canonical_name"] = obj
    if drop in ("name", "all") and obj:
        obj = "object"
    src = None if drop in ("source", "all") else tmpl.get("source")
    cmd = Command(skill=tmpl["skill"], object=Ref(obj) if obj else None,
                  target=Ref(tgt) if tgt else None,
                  source=src, direction=tmpl.get("direction"))
    if sentence_rename:
        # sentence checkpoints: the sentence run_skill builds from the named command (to_sentence), so a
        # rename reaches the sentence policy as it would in an agent episode
        from rua_harness.command import to_sentence
        info["sentence"] = to_sentence(cmd)
    no_pt = drop in ("point", "all")
    has = [pts[0] is not None and not no_pt and obj is not None,
           pts[1] is not None and not no_pt]
    if task == "NavigateKitchen":
        has = [False, pts[1] is not None and not no_pt]
    return {"kv_text": to_policy_text(cmd), "grasp_world": pts[0], "place_world": pts[1], "has": has,
            "true_grasp_world": None if part.object_pos is None and _is_pick(task) else
            (part.object_pos if _is_pick(task) else true_fixture_grasp), **info}


def points_tensor_input(cmd: dict, state: np.ndarray) -> np.ndarray:
    """[2, 4] base-frame points + presence, as CommandDataset produces in training."""
    from policy.variants import world_to_base
    out = np.zeros((2, 4), np.float32)
    for k, (key, h) in enumerate(zip(("grasp_world", "place_world"), cmd["has"])):
        if h:
            out[k, :3] = world_to_base(cmd[key], state)
            out[k, 3] = 1
    return out
