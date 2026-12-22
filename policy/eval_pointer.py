"""Policy evaluation with points from the pointing model (command_mode "pointer"). docs/pointing_model.md.

Same episodes, seeds and CSV columns as policy/eval.py. The command's words are the perfect command's
(commands_gt.perfect_command); its grasp point (and, for pick tasks, its place point) is replaced at reset
by the pointing model's pixel on the camera it trusts most, lifted to 3D with that camera's depth. The
pointing model sees only the reset images and the words. Ground truth is used for grading only
(grasp_err_cm, place_err_cm). The policy's point is then drawn (points_2d) or sent (points_3d*) as usual.

    python -m policy.eval_pointer --ckpt CKPT --pointer $PROJ/checkpoints/pointer_v1/pointer.pt \
        --tasks OpenDrawer --episodes 50 --out results/x.csv

Kept in its own file because policy/eval.py is under parallel edits; it reuses PolicyRunner and run_episode.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

from policy import paths, sim
from policy.nav_controller import holding


def pointer_command(pointer, env, obs, cmd: dict, text: str, cams=("left", "right", "wrist"),
                    roles=("grasp", "place"), truth: dict | None = None, min_conf: float = -1.0,
                    min_vis: float = -1.0, lift: str = "pixel", push_m: float = 0.0, tri_roles=()) -> dict:
    """Replace the command's points with the pointing model's. Returns grading info. roles limits which points are
    re-pointed; truth ({key: world point}, grading only) is what errors are measured against (default: cmd itself,
    the perfect command at reset); a point whose confidence is not above min_conf is left unchanged.
    lift "pixel" (default) lifts with the pointed pixel's depth; "near9" with the nearest valid depth in the 9x9 window
    around it (pointer track rank 2/3: thin parts and wire racks let the pixel's ray pass through); push_m then moves
    the point that far further along the camera ray (rank 2, set on non-eval scenes)."""
    from policy.pointer import choose_camera
    from simlib.camera import views
    v = views(env, obs, [sim.CAMERAS[c] for c in ("left", "right", "wrist")])
    v = {c: v[sim.CAMERAS[c]] for c in ("left", "right", "wrist")}
    imgs = {c: v[c].rgb for c in cams}
    info = {}
    for key, role, k in (("grasp_world", "grasp", 0), ("place_world", "place", 1)):
        if not cmd["has"][k] or role not in roles:
            continue
        pred = pointer.point(imgs, text, role)
        c = choose_camera(pred, cams)
        u, vv = int(round(np.clip(pred[c]["u"], 0, 255))), int(round(np.clip(pred[c]["v"], 0, 255)))
        d = v[c].depth[vv, u]
        if not np.isfinite(d) or d <= 0:
            continue                                   # keep the perfect point; logged as no_lift
        if lift == "near9":
            w = v[c].depth[max(vv - 4, 0):vv + 5, max(u - 4, 0):u + 5]
            w = w[np.isfinite(w) & (w > 0)]
            d = float(w.min()) if w.size else float(d)
        elif lift != "pixel":
            raise ValueError(f"lift {lift!r}")
        from simlib.camera import pixel_to_world as _p2w
        p = np.asarray(_p2w([u, vv], float(d), v[c].K, v[c].T_world_cam), np.float64).reshape(3)
        if role in tri_roles:
            # RACK-TRI-v1 (research 407, frozen Dec 20): the closest-approach midpoint of the left and right pointer
            # rays, used when it lies in front of both cameras; otherwise the lift above stays
            tri = triangulate(pred, v)
            info[f"{role}_tri_used"] = int(tri is not None)
            if tri is not None:
                p, c = tri, "tri"
        if push_m:
            o = np.asarray(v[c].T_world_cam, float)[:3, 3]
            p = p + push_m * (p - o) / max(float(np.linalg.norm(p - o)), 1e-9)
        cc = choose_camera(pred, cams) if c == "tri" else c
        conf = pred[cc]["vis"] * pred[cc]["peak"]
        if conf <= min_conf or pred[cc]["vis"] <= min_vis:
            info[f"{role}_skipped"] = 1
            continue
        true = np.asarray((truth or cmd)[key], np.float64)
        info[f"{role}_err_cm"] = round(100 * float(np.linalg.norm(p - true)), 1)
        info[f"{role}_cam"] = c
        info[f"{role}_uv"] = f"{u},{vv}"
        info[f"{role}_conf"] = round(conf, 3)
        cmd[key] = p
    return info


def triangulate(pred: dict, v: dict) -> np.ndarray | None:
    """Two-camera triangulation (pointer_look.py, research 407): rays from the left and right cameras through the
    pointer's pixels; the midpoint of their closest approach, or None when the rays are parallel or the point is
    not in front of both cameras."""
    from simlib.camera import pixel_to_world as _p2w
    o_, d_ = [], []
    for c in ("left", "right"):
        if c not in pred or c not in v:
            return None
        o = np.asarray(v[c].T_world_cam, float)[:3, 3]
        q = np.asarray(_p2w([pred[c]["u"], pred[c]["v"]], 1.0, v[c].K, v[c].T_world_cam), float).reshape(3)
        o_.append(o)
        d_.append((q - o) / np.linalg.norm(q - o))
    w0 = o_[0] - o_[1]
    b, d1, e1 = float(d_[0] @ d_[1]), float(d_[0] @ w0), float(d_[1] @ w0)
    den = 1.0 - b * b
    if den <= 1e-6:
        return None
    s1, s2 = (b * e1 - d1) / den, (e1 - b * d1) / den
    if not (s1 > 0 and s2 > 0):
        return None
    return (o_[0] + s1 * d_[0] + o_[1] + s2 * d_[1]) / 2


def place_from_face(env, obs, pointer, sentence: str, depth_in: float, z: float, z_range=(1.1, 1.9)) -> dict:
    """Research D23: the place point from the cabinet face. The pointing model finds the cabinet (grasp role on a
    cabinet sentence: it knows door handles from OpenCabinet) among peaks at wall-cabinet height, the fixture front
    plane around it gives the facing (policy/base_seen.py, RANSAC), and the point moves depth_in metres inward
    along it at height z (the median of the demos' place labels). Images, depth and camera poses only.
    Returns {found, p (world), psi, facing_ok, cam}."""
    from policy import base_seen
    r = base_seen.perceive2(env, obs, pointer, sentence, z_range=z_range)
    if not r["found"]:
        return {"found": False}
    p, psi = np.asarray(r["p"], float), float(r["psi"])
    # tuned on seeds 2000-2019 (journal Dec 01 01:05): psi points out of the fixture and the seen point is a door
    # handle or edge 0.2-0.6 m off the cabinet centre, so the frozen rule goes straight ahead of the robot (the stock
    # start faces the cabinet) to the seen depth + depth_in. Median xy error 17 cm where found (14/20).
    bxy, byaw = base_seen.base_pose(obs)
    h = np.array([np.cos(byaw), np.sin(byaw)])
    fwd = float((p[:2] - bxy) @ h) + depth_in
    q = np.array([bxy[0] + fwd * h[0], bxy[1] + fwd * h[1], z])
    return {"found": True, "p": q, "seen": p, "psi": psi, "facing_ok": r["facing_ok"], "cam": r["cam"]}


from policy.eval import done_seeds  # noqa: E402  (RUA_RESUME)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pointer", required=True, help="pointing model checkpoint (policy/pointer.py)")
    ap.add_argument("--tasks", nargs="+", default=paths.SMOKE_TASKS)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--text", default="kv_text", choices=["kv_text", "lang", "object"],
                    help="words given to the pointing model")
    ap.add_argument("--pointer-cams", nargs="+", default=["left", "right", "wrist"])
    ap.add_argument("--place", default="pointer", choices=["pointer", "perfect"],
                    help="pick tasks: place point from the pointing model or from the perfect command")
    ap.add_argument("--demo-scenes", default="", help="JSON task -> demo episode ids: replay those initial scenes "
                    "(as policy/eval.py; e.g. $SCR/splits/objsplit2_val.json)")
    ap.add_argument("--drop", default="", choices=["", "name"],
                    help="name: the policy's text has no object name; the pointing model still reads the full "
                         "perfect command's words (the agent knows the name, the policy does not)")
    ap.add_argument("--repoint", type=int, default=0,
                    help="research D18: while the gripper is closed (finger opening < 3 cm, the robot's own state), "
                         "re-run the pointing model on the place target every N policy calls (8 steps each) on the "
                         "current images, lift with depth and update the command's place point when its confidence "
                         "is above 0; 0 = off")
    ap.add_argument("--repoint-once-vis", type=float, default=0.0,
                    help="research D18 arm 2: at every policy call, re-point the place target once, the first time "
                         "the pointer's visibility for it on its chosen camera exceeds this value (e.g. 0.5); 0 = off")
    ap.add_argument("--place-face", action="store_true",
                    help="research D23: place point from the cabinet face (place_from_face) instead of the pointer's "
                         "place role; the grasp point stays the pointer's")
    ap.add_argument("--face-sentence", default="Open the cabinet door.")
    ap.add_argument("--face-depth", type=float, default=0.25, help="metres past the seen cabinet face (tuned)")
    ap.add_argument("--face-z", type=float, default=1.85, help="place height (perfect-command place label, constant 1.85 m)")
    ap.add_argument("--place-prior", default="", help="'fwd,lat': place point at this offset (m) in the robot's frame at "
                    "reset, height --face-z; no perception (a demo prior; valid when the robot starts at the task's "
                    "stock pose). Tuned on seeds 2000-2019: 0.62,-0.01")
    ap.add_argument("--lift", default="pixel", choices=["pixel", "near9"],
                    help="pointer track: depth for the lift (near9 = nearest valid depth in a 9x9 window)")
    ap.add_argument("--push-m", type=float, default=0.0, help="pointer track: push the lifted point along the ray (m)")
    ap.add_argument("--lift-tasks", nargs="*", default=None, help="apply --lift/--push-m to these tasks only (default all)")
    ap.add_argument("--rack-tri", action="store_true",
                    help="RACK-TRI-v1 (research 407): SlideDishwasherRack grasp from two-camera triangulation when the "
                         "point is in front of both cameras (default off)")
    ap.add_argument("--probe", action="store_true", help="score the command points only, no policy episode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--video-dir", default="", help="save every episode as <task>_seed<seed>_<ok|fail>.mp4 (failure notes)")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    import torch
    from policy.eval import COLS, PolicyRunner, run_episode
    from policy.pointer import Pointer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runner = PolicyRunner(a.ckpt, device=dev)          # policy before the env (Mac render bug, server.py)
    pointer = Pointer(a.pointer, device=dev)
    ck = Path(a.ckpt)
    step = int(ck.stem.split("_")[-1]) if ck.stem.startswith("ckpt_") else ""
    run_id = ck.parent.name
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0   # a killed shard can leave an empty file (Dec 22 faucet reruns: resumed shards had no header)
    extra = ["model_seconds", "command_mode", "demo_episode", "pointer_ckpt", "pointer_text", "grasp_err_cm", "place_err_cm",
             "grasp_cam", "place_cam", "grasp_uv", "place_uv", "grasp_conf", "place_conf", "min_dist_cmd_cm",
             "min_dist_true_cm", "objective", "nfe", "z0", "repoint_calls", "repoint_updates", "place_err_final_cm",
             "face_found", "place_err_xy_cm", "face_facing_ok", "grasp_tri_used", "place_tri_used",
             "grasp_cmd_world", "grasp_true_world", "eef_closest_true_world"]   # logging only (research 418, Dec 21)
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS + extra, extrasaction="ignore")
    if new:
        w.writeheader()
    commit = paths.code_commit()
    for task in a.tasks:
        env = sim.make_env(paths.task_dir(task), cams=["left", "right", "wrist"], size=256, depth=True)
        H = paths.horizon(task)
        n_ok = 0
        skip = done_seeds(out, task)
        for i in range(a.shard, a.episodes, a.nshards):
            seed = a.seed0 + i
            if seed in skip:
                continue
            torch.manual_seed(seed)
            demo_ep = ""
            if a.demo_scenes:
                eps = json.loads(Path(a.demo_scenes).read_text())[task]
                if i >= len(eps):
                    continue
                demo_ep = eps[i]
                obs0 = sim.reset_to_episode(env, paths.task_dir(task), demo_ep)
            else:
                env.rng = np.random.default_rng(seed)
                obs0 = env.reset()
            instr = env.get_ep_meta().get("lang", "")
            full_words = None
            if a.drop:
                from policy.commands_gt import perfect_command
                full_words = perfect_command(env, task, rng=np.random.default_rng(seed + 7))["kv_text"]
            cmd = runner.set_task(task, instr, env=env, cmd_opts={"drop": a.drop} if a.drop else {},
                                  rng=np.random.default_rng(seed + 7))
            true_g = None if runner.cmd is None or not runner.cmd["has"][0] else np.asarray(runner.cmd["grasp_world"]).copy()
            info = {}
            if runner.cmd is not None:
                words = {"kv_text": full_words or runner.cmd["kv_text"], "lang": instr}.get(a.text)
                if a.text == "object":
                    from policy.label_commands import ep_names
                    from rua_harness.command import ATOMIC_SEEN
                    from policy.commands_gt import _is_pick
                    words = (ep_names(env.get_ep_meta())["objects"].get("obj", "").replace("_", " ")
                             if _is_pick(task) else ATOMIC_SEEN[task].get("object", ""))
                keep_place = runner.cmd["place_world"] if a.place == "perfect" else None
                true_p0 = np.asarray(runner.cmd["place_world"]).copy() if runner.cmd["has"][1] else None
                lk = {} if (a.lift_tasks is not None and task not in a.lift_tasks) else {"lift": a.lift, "push_m": a.push_m}
                if a.rack_tri and task == "SlideDishwasherRack":
                    lk["tri_roles"] = ("grasp",)
                info = pointer_command(pointer, env, obs0, runner.cmd, words, tuple(a.pointer_cams), **lk)
                if keep_place is not None:
                    runner.cmd["place_world"] = keep_place
                    info.pop("place_err_cm", None)
                if a.place_prior and runner.cmd["has"][1]:
                    from policy import base_seen
                    fwd, lat = (float(x) for x in a.place_prior.split(","))
                    bxy, byaw = base_seen.base_pose(obs0)
                    hh = np.array([np.cos(byaw), np.sin(byaw)]); ll = np.array([-hh[1], hh[0]])
                    q = np.r_[bxy + fwd * hh + lat * ll, a.face_z]
                    info["place_err_cm"] = round(100 * float(np.linalg.norm(q - true_p0)), 1)
                    info["place_err_xy_cm"] = round(100 * float(np.linalg.norm((q - true_p0)[:2])), 1)
                    runner.cmd["place_world"] = q
                if a.place_face and runner.cmd["has"][1]:
                    pf = place_from_face(env, obs0, pointer, a.face_sentence, a.face_depth, a.face_z)
                    info["face_found"] = int(pf["found"])
                    if pf["found"]:
                        info["place_err_cm"] = round(100 * float(np.linalg.norm(pf["p"] - true_p0)), 1)
                        info["place_err_xy_cm"] = round(100 * float(np.linalg.norm((pf["p"] - true_p0)[:2])), 1)
                        info["face_facing_ok"] = pf["facing_ok"]
                        runner.cmd["place_world"] = pf["p"]
            true_p = None if runner.cmd is None or not runner.cmd["has"][1] else np.asarray(runner.cmd["place_world"]).copy()
            rp = {"n": 0, "upd": 0, "err": None, "once": False}

            def policy_fn(o, t):
                if (a.repoint and true_p is not None and t > 0 and t % (8 * a.repoint) == 0
                        and holding(sim.state16(o))):
                    rp["n"] += 1
                    inf = pointer_command(pointer, env, o, runner.cmd, words, tuple(a.pointer_cams), roles=("place",),
                                          truth={"place_world": true_p}, min_conf=0.0)
                    if "place_err_cm" in inf:
                        rp["upd"] += 1
                        rp["err"] = inf["place_err_cm"]
                if a.repoint_once_vis and true_p is not None and t > 0 and not rp["once"]:
                    rp["n"] += 1
                    inf = pointer_command(pointer, env, o, runner.cmd, words, tuple(a.pointer_cams), roles=("place",),
                                          truth={"place_world": true_p}, min_vis=a.repoint_once_vis)
                    if "place_err_cm" in inf:
                        rp["once"], rp["upd"], rp["err"] = True, 1, inf["place_err_cm"]
                return runner.act(o)
            track = {"cmd": [], "true": [], "eef": []}
            g_cmd = runner.cmd["grasp_world"] if runner.cmd is not None and runner.cmd["has"][0] else None

            def on_step(o):
                e = np.asarray(o["robot0_eef_pos"])
                if g_cmd is not None:
                    track["cmd"].append(np.linalg.norm(e - g_cmd))
                if true_g is not None:
                    track["true"].append(np.linalg.norm(e - true_g))
                    track["eef"].append(e.copy())
            if a.probe:
                row = dict(task=task, episode=i, seed=seed, success=0, code_commit=commit, command_mode="probe", **info)
                w.writerow(row); f.flush()
                print(json.dumps({k: row.get(k) for k in ("seed", "grasp_err_cm", "place_err_cm", "place_err_xy_cm",
                                                          "face_found")}), flush=True)
                continue
            frames = [] if a.video_dir else None
            r = run_episode(env, task, seed, policy_fn, H, reset_obs=obs0, on_step=on_step, video=frames)
            if frames:
                import imageio
                Path(a.video_dir).mkdir(parents=True, exist_ok=True)
                imageio.mimsave(Path(a.video_dir) / f"{task}_seed{seed}_{'ok' if r['success'] else 'fail'}.mp4",
                                frames[::2], fps=10)
            if a.repoint or a.repoint_once_vis:
                info.update(repoint_calls=rp["n"], repoint_updates=rp["upd"], place_err_final_cm=rp["err"] if rp["err"] is not None else info.get("place_err_cm", ""))
            n_ok += r["success"]
            row = dict(task=task, episode=i, seed=seed, success=r["success"], seconds=r["seconds"], llm_calls=0,
                       input_tokens=0, output_tokens=0, cost_usd=0, code_commit=commit, checkpoint_step=step,
                       format=runner.format, run_id=run_id, steps=r["steps"], instruction=cmd.get("text", instr),
                       model_seconds=r["model_seconds"], command_mode="pointer" + ("" if a.place == "pointer" else "_grasp")
                       + ("_place_prior_SHORTCUT" if a.place_prior else "") + ("_place_face" if a.place_face else "")
                       + (f"_drop_{a.drop}" if a.drop else "")
                       + (f"_lift_{a.lift}_push{a.push_m:g}" if (a.lift != "pixel" or a.push_m)
                          and (a.lift_tasks is None or task in a.lift_tasks) else ""), demo_episode=demo_ep,
                       pointer_ckpt=str(Path(a.pointer).parent.name), pointer_text=a.text,
                       min_dist_cmd_cm=round(100 * min(track["cmd"]), 1) if track["cmd"] else "",
                       min_dist_true_cm=round(100 * min(track["true"]), 1) if track["true"] else "",
                       objective=runner.objective, nfe=runner.nfe, z0=runner.z0, **info)
            xyz = lambda v: json.dumps([round(float(x), 4) for x in v])  # noqa: E731
            if g_cmd is not None:
                row["grasp_cmd_world"] = xyz(g_cmd)
            if true_g is not None:
                row["grasp_true_world"] = xyz(true_g)
                if track["eef"]:
                    row["eef_closest_true_world"] = xyz(track["eef"][int(np.argmin(track["true"]))])
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row.get(k) for k in ("task", "episode", "success", "grasp_err_cm", "grasp_cam",
                                                      "place_err_cm")}), flush=True)
        env.close()
        print(f"EVAL {task}: {n_ok}/{len(range(a.shard, a.episodes, a.nshards))} succeeded", flush=True)
    f.close()


if __name__ == "__main__":
    main()
