"""LIBERO samples for the pointing model (policy/pointer.py), Table 3 full system v2 on LIBERO (Adi, Dec 3: yes).

pointer_v1 was trained on RoboCasa only and marks the most visible object on LIBERO images (gate 1 b,
docs/full_system_v2.md). This builds the same kind of samples from LIBERO-90 demos so the same model and trainer
make a LIBERO pointer. One sample = one demo at one frame: the agentview image (the pointer's "left" camera) and the
wrist image (256, JPEG 95), the texts, and the grasp and place points from the simulator projected into both cameras.
Labels come from simulator state at training time only; at test the model sees images and text only.

Points and words are the ones full_system uses at test time: the first BDDL goal predicate of the task; grasp = the
target object's body (on / in), the button (turn on / off) or the drawer body (open / close); place = the BDDL
region site; words = points.human of the target / place name.

Sets (written to <out>/<set>/<task>.pkl):
  train         LIBERO-90 tasks outside the held-out scenes, demos 0-39, frames at 0, 30% and 60% of the demo
  heldout_seen  the 13 tasks arm A was trained on, demos 40-49 (never in train), frame 0
  val_unseen    every task of the held-out scenes (never in train: new layouts and some new objects), demos 40-49,
                frame 0
Evaluation sets also store each camera's point map (robot base frame, metres, 128 px), so a predicted pixel is
lifted exactly as full_system lifts it. Grasp and place points are stored in the base frame too.

    python -m policy.libero.pointer_data --set train --task KITCHEN_SCENE3_turn_on_the_stove --out $SCR/pointer_libero
"""
from __future__ import annotations

import argparse
import io
import pickle
from pathlib import Path

import numpy as np

HOLDOUT_SCENES = ("KITCHEN_SCENE10", "LIVING_ROOM_SCENE4", "STUDY_SCENE3")   # none is used by a LIBERO-10 task
N_TRAIN_DEMOS = 40
CAMS = {"left": "agentview", "wrist": "robot0_eye_in_hand"}
SIZE = 256
VIS_TOL = 0.10        # as policy/pointer_data.visible: hidden if the surface at the pixel is > 10 cm nearer


def scene(task: str) -> str:
    return task.split("_SCENE")[0] + "_SCENE" + task.split("_SCENE")[1].split("_")[0]


def tasks_for(which: str) -> list[str]:
    from policy.libero import sim
    from policy.libero.full_system import SKILLS
    names = [sim.task_info("libero_90", i)["name"] for i in range(sim.n_tasks("libero_90"))]
    if which == "train":
        return [n for n in names if scene(n) not in HOLDOUT_SCENES]
    if which == "heldout_seen":
        return list(SKILLS)
    if which == "val_unseen":
        return [n for n in names if scene(n) in HOLDOUT_SCENES]
    raise ValueError(which)


def jpeg(img: np.ndarray, q: int = 95) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(img).save(b, format="JPEG", quality=q)
    return b.getvalue()


def words(spec: dict) -> tuple[str, str | None]:
    """(grasp words, place words) exactly as full_system.skill_info gives the pointer at test time."""
    from policy.libero import prims as P
    from policy.libero.full_system import place_name
    from policy.libero.points import human
    g = human(spec["target"]) if spec["pred"] in ("on", "in") else P.command_text(spec).split(" object ", 1)[1]
    return g, (None if spec["place"] is None else human(place_name(spec["place"])))


def project(env, p_world, pms: dict) -> tuple[dict, dict]:
    """(camera -> (u, v, z) at 256 px, camera -> visible) for a world point."""
    from policy.libero import prims as P
    from policy.libero.points import camera, world_to_pixel
    px, vis = {}, {}
    for c, name in CAMS.items():
        K, T = camera(env, SIZE, name)
        u, v, z = world_to_pixel(p_world, K, T)
        px[c] = (u, v, z)
        ok = z > 0 and 0 <= u < SIZE and 0 <= v < SIZE
        if ok:
            s = P.PM_SIZE / SIZE
            w = pms[c][:, min(int(v * s), P.PM_SIZE - 1), min(int(u * s), P.PM_SIZE - 1)].astype(np.float64)
            if not np.isfinite(w).all():
                ok = False
            else:
                d = (np.linalg.inv(T) @ np.r_[w, 1.0])[2]      # camera depth of the visible surface
                ok = bool(d > z - VIS_TOL)
        vis[c] = ok
    return px, vis


def sample_at(env, task: str, obs: dict, lang: str, keep_pm: bool) -> dict:
    from policy.libero import prims as P
    from policy.libero import sim
    spec = P.goal_spec(env)
    e = env.env
    base = P.base_pose(env)
    _, main = P.target_bodies(env, spec)
    gw = np.array(e.sim.data.body_xpos[main], np.float64)
    pw = P.place_point(env, spec)
    pms = {c: P.point_map(env, n, P.PM_SIZE, None) for c, n in CAMS.items()}          # world frame, for visibility
    ims = sim.images(obs, ("agentview", "wrist"), size=SIZE)
    gwords, pwords = words(spec)
    s = {"task": task, "kv_text": P.command_text(spec), "lang": lang, "object": gwords, "target": pwords or "",
         "has_place": pw is not None, "pred": spec["pred"],
         "grasp_world": P.to_base(gw, base).tolist(), "place_world": None if pw is None else P.to_base(pw, base).tolist(),
         "img": {"left": jpeg(ims[0]), "wrist": jpeg(ims[1])}}
    s["grasp_px"], s["grasp_vis"] = project(env, gw, pms)
    if pw is not None:
        s["place_px"], s["place_vis"] = project(env, pw, pms)
    else:
        s["place_px"], s["place_vis"] = {c: None for c in CAMS}, {c: False for c in CAMS}
    if keep_pm:
        s["pm"] = {c: P.point_map(env, n, P.PM_SIZE, base).astype(np.float16) for c, n in CAMS.items()}
    return s


def demo_range(which: str) -> range:
    return range(0, N_TRAIN_DEMOS) if which == "train" else range(N_TRAIN_DEMOS, 50)


def build(task: str, which: str, out: Path, fracs=None, limit: int = 0) -> int:
    import h5py
    from policy.libero import sim
    from policy.libero.data import demo_path, task_language
    from policy.libero.full_system import bddl_path
    fracs = fracs or ((0.0, 0.3, 0.6) if which == "train" else (0.0,))
    path = demo_path("libero_90/" + task)
    lang = task_language(path)
    env = sim.make_env(bddl_path("libero_90", task), size=sim.RAW_SIZE)
    rows, skipped = [], 0
    with h5py.File(path, "r") as h:
        keys = sim.demo_keys(h)
        eps = [i for i in demo_range(which) if i < len(keys)]
        if limit:
            eps = eps[:limit]
        for i in eps:
            d = h["data"][keys[i]]
            states = d["states"][()]
            try:
                sim.reset_to_demo(env, d)
            except ValueError as ex:
                # some LIBERO-90 demo XMLs name objects the task's own scene lacks (LIVING_ROOM_SCENE4,
                # new_salad_dressing_1_g0): rebuild the env from the BDDL and load the demo's states into it
                print(f"demo xml fails for {task} demo {i} ({str(ex)[:80]}); using the BDDL scene", flush=True)
                env.close()
                env = sim.make_env(bddl_path("libero_90", task), size=sim.RAW_SIZE)
                env.reset()
                try:
                    env.set_init_state(states[0])
                except Exception as ex2:               # states do not fit the BDDL scene either: skip the task
                    print(f"skip task {task}: {str(ex2)[:120]}", flush=True)
                    break
            for fr in fracs:
                t = int(round(fr * (len(states) - 1)))
                obs = env.set_init_state(states[t])
                try:
                    s = sample_at(env, task, obs, lang, keep_pm=which != "train")
                except (ValueError, LookupError, KeyError) as ex:       # a goal the labeller cannot read: skip, count
                    skipped += 1
                    print(f"skip {task} demo {i} t {t}: {ex}", flush=True)
                    continue
                s.update(episode=i, frame=t, frac=fr, set=which)
                rows.append(s)
    env.close()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{task}.pkl", "wb") as f:
        pickle.dump(rows, f, protocol=4)
    vis = sum(any(r["grasp_vis"].values()) for r in rows)
    print(f"wrote {len(rows)} samples ({skipped} skipped, grasp visible in {vis}) to {out / (task + '.pkl')}", flush=True)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="train", choices=["train", "heldout_seen", "val_unseen"])
    ap.add_argument("--task", nargs="*", default=None, help="libero_90 task names (default: every task of the set)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True, help="root; samples go to <out>/<set>/<task>.pkl")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    tasks = a.task or tasks_for(a.set)
    for t in tasks[a.shard::a.nshards]:
        build(t, a.set, Path(a.out) / a.set, limit=a.limit)


if __name__ == "__main__":
    main()
