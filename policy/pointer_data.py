"""Training and evaluation samples for the pointing model (docs/pointing_model.md).

One sample = one demo at one frame: the left, right and wrist images (256, JPEG 95), the command texts,
and the grasp and place points from the simulator (commands_gt.perfect_command at that frame), each
projected into every camera. Labels come from simulator state, as Adi allowed (STANDING_ORDERS, answer 2):
training kitchens and objects only (split v2 training demos); at test the model sees images only.

    python -m policy.pointer_data --task OpenDrawer --set train --out $SCR/pointer/train/OpenDrawer_0.pkl
    python -m policy.pointer_data --task PickPlaceCounterToCabinet --set val_unseen --depth --out ...

Sets (built from $SCR/splits, split v2):
  train        objsplit2_train_all18 demos, minus the last 50 demos of each smoke task; frames 0, 15%, 30%
  heldout_seen last 50 demos of each smoke task that pass the v2 object filter (seen objects, unseen scenes)
  val_unseen   objsplit2_val (pick tasks whose target category is held out)
Evaluation sets use frame 0 only and store depth, so a predicted pixel can be lifted to 3D.
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
from pathlib import Path

import numpy as np

CAMS = ("left", "right", "wrist")
SPLITS = Path("/nfs/roberts/scratch/pi_dr877/ak3288/splits")
SMOKE_HOLDOUT = 50          # the smoke training file leaves out the last 50 demos of each smoke task


def episode_list(task: str, which: str, splits: Path = SPLITS) -> list[int]:
    from policy import paths
    from policy.extract_frames import episode_lengths
    tr = json.loads((splits / "objsplit2_train_all18.json").read_text()).get(task, [])
    if which == "val_unseen":
        return json.loads((splits / "objsplit2_val.json").read_text()).get(task, [])
    n = len(episode_lengths(paths.task_dir(task)))
    last = set(range(n - SMOKE_HOLDOUT, n)) if task in paths.SMOKE_TASKS else set()
    if which == "train":
        return [e for e in tr if e not in last]
    if which == "heldout_seen":
        return [e for e in tr if e in last]
    raise ValueError(which)


def jpeg(img: np.ndarray, q: int = 95) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(img).save(b, format="JPEG", quality=q)
    return b.getvalue()


def visible(px, view, tol: float = 0.10) -> bool:
    """In the image and not hidden: the depth at the pixel is within `tol` m of the point's own depth
    (the point is an object centre or a part, so its surface is a few cm nearer)."""
    if px is None:
        return False
    u, v, z = px
    if z <= 0 or not (0 <= u < 256 and 0 <= v < 256):
        return False
    d = view.depth[int(round(min(v, 255))), int(round(min(u, 255)))] if view.depth is not None else np.nan
    return bool(np.isfinite(d) and d > z - tol)


def project(p_world, views: dict, state: np.ndarray) -> dict:
    """(u, v, z) of a world point in each camera. left/right via base_to_pixel (the policy's drawing
    convention), wrist via the live camera pose. Also returns the left-camera gap between the two."""
    from policy.variants import base_to_pixel, world_to_base
    out = {}
    for c, v in views.items():
        if p_world is None:
            out[c] = None
            continue
        if c in ("left", "right"):
            out[c] = tuple(float(x) for x in base_to_pixel(world_to_base(p_world, state), c))
        else:
            uv, z = v.world_to_pixel(p_world)
            out[c] = (float(uv[0]), float(uv[1]), float(z))
    return out


def sample_at(env, task: str, obs: dict, with_depth: bool, ep_meta: dict) -> dict:
    from policy import sim
    from policy.commands_gt import _is_pick, perfect_command
    from policy.label_commands import ep_names
    from simlib.camera import views as make_views
    cmd = perfect_command(env, task)
    st = sim.state16(obs)
    vs = make_views(env, obs, [sim.CAMERAS[c] for c in CAMS])
    vs = {c: vs[sim.CAMERAS[c]] for c in CAMS}
    names = ep_names(ep_meta)
    from rua_harness.command import ATOMIC_SEEN
    tmpl = ATOMIC_SEEN[task]
    obj = names["objects"].get("obj", "").replace("_", " ") if _is_pick(task) else tmpl.get("object", "")
    g = cmd["grasp_world"] if cmd["has"][0] else None
    p = cmd["place_world"] if cmd["has"][1] else None
    s = {"task": task, "state": st.astype(np.float32), "kv_text": cmd["kv_text"], "lang": ep_meta.get("lang", ""),
         "object": obj or tmpl.get("object", ""), "target": tmpl.get("target", ""),
         "grasp_world": g, "place_world": p,
         "grasp_px": project(g, vs, st), "place_px": project(p, vs, st),
         "img": {c: jpeg(v.rgb) for c, v in vs.items()},
         "K": {c: v.K.astype(np.float32) for c, v in vs.items()},
         "T": {c: v.T_world_cam.astype(np.float64) for c, v in vs.items()}}
    s["grasp_vis"] = {c: visible(s["grasp_px"][c], vs[c]) for c in CAMS}
    s["place_vis"] = {c: visible(s["place_px"][c], vs[c]) for c in CAMS}
    if g is not None:      # convention check: base_to_pixel vs the live camera pose for the left camera
        uv, _ = vs["left"].world_to_pixel(g)
        s["left_proj_gap_px"] = float(np.hypot(uv[0] - s["grasp_px"]["left"][0], uv[1] - s["grasp_px"]["left"][1]))
    if with_depth:
        s["depth"] = {c: np.nan_to_num(v.depth, nan=0.0).astype(np.float16) for c, v in vs.items()}
    return s


def build(task: str, which: str, out: Path, shard: int = 0, nshards: int = 1, fracs=(0.0, 0.15, 0.3),
          depth: bool = False, limit: int = 0, splits: Path = SPLITS) -> int:
    from policy import paths, sim
    eps = episode_list(task, which, splits)[shard::nshards]
    if limit:
        eps = eps[:limit]
    ds = paths.task_dir(task)
    env = sim.make_env(ds, cams=list(CAMS), size=256, depth=True)
    rows = []
    for k, ep in enumerate(eps):
        states, _, ep_meta = sim.episode_extras(ds, ep)
        obs = sim.reset_to_episode(env, ds, ep)
        for fr in fracs:
            t = int(round(fr * (len(states) - 1)))
            if t > 0:
                env.sim.set_state_from_flattened(states[t])
                env.sim.forward()
                obs = env._get_observations(force_update=True)
            try:
                s = sample_at(env, task, obs, depth, ep_meta)
            except Exception as e:           # a scene where the part cannot be found: skip, count
                print(f"skip {task} ep {ep} t {t}: {e}", flush=True)
                continue
            s.update(episode=int(ep), frame=t, frac=fr, set=which)
            rows.append(s)
        if k % 20 == 0:
            print(f"{task} {which} {k + 1}/{len(eps)} demos, {len(rows)} samples", flush=True)
    env.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(rows, f, protocol=4)
    print(f"wrote {len(rows)} samples to {out}", flush=True)
    return len(rows)


def load(paths_: list[Path]) -> list[dict]:
    rows = []
    for p in paths_:
        with open(p, "rb") as f:
            rows += pickle.load(f)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--set", default="train", choices=["train", "heldout_seen", "val_unseen"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--fracs", type=float, nargs="+", default=None)
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", default=str(SPLITS))
    a = ap.parse_args()
    fracs = a.fracs if a.fracs else ((0.0, 0.15, 0.3) if a.set == "train" else (0.0,))
    build(a.task, a.set, Path(a.out), a.shard, a.nshards, tuple(fracs), a.depth or a.set != "train", a.limit,
          Path(a.splits))


if __name__ == "__main__":
    main()
