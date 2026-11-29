"""Navigation inside a composite task: start at the demo's navigation segment, drive, then place.

DeliverStraw's demos run OpenDrawer > pick the straw > NavigateKitchen ("navigate to the cup on the dining
counter") > place the straw in the glass cup. The whole-chain runs never open the drawer, so they never reach
navigation. This test isolates it: restore the demo's saved simulator state at the first frame of the
NavigateKitchen segment (straw in hand), run one navigation method, then run the remaining subtasks with the
sentence policy (as policy/composite.py run_chain, slack x the demo's segment length), and grade.

Navigation methods (--nav):
  replay           the demo's own recorded actions for the segment (reference: is the hand-off itself sound?)
  policy           the sentence checkpoint with the demo's sentence, NavigateKitchen statistics
  goal             a sentence_goal checkpoint, goal = the demo's base pose at the segment's end (oracle pose)
  controller_pose  policy/nav_controller.py, goal = the same demo end pose (oracle pose)
  controller_point policy/nav_controller.py, target = the glass cup's position (oracle point, a stand-in for the
                   agent's pointed 3D target), standoff --standoff, facing the cup from the approach direction
Oracle commands are stand-ins for a strong agent, as policy/commands_gt.py gives the point formats; the
navigation method never sees the success check.

Grading per episode: reached = base within 0.2 m and cos(heading error) >= 0.98 of the demo's end pose (the
NavigateKitchen test); then in_cup and composite success after the remaining subtasks.

    python -m policy.nav_segment --nav controller_point --ckpt SENTENCE_CKPT --episodes 50 --out results/x.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

from policy import paths, sim
from policy.variants import goal_features, yaw_of

TASK = "DeliverStraw"
NAV_TARGET_OBJ = {"DeliverStraw": "glass_cup"}


def nav_segment(segs: list) -> int:
    for k, g in enumerate(segs):
        if g["name"] == "NavigateKitchen" or re.search(r"navigate", g["lang"], re.I):
            return k
    raise ValueError("no navigation segment")


def main() -> None:
    from policy.composite import atomic_for, composite_dir, get_labeler_for, progress, subtask_segments
    from policy.handoff import restore
    from policy.nav_controller import navigate
    from policy.run_skill import _runner, default_device, run_skill
    ap = argparse.ArgumentParser()
    ap.add_argument("--nav", required=True, choices=["replay", "policy", "goal", "controller_pose", "controller_point"])
    ap.add_argument("--ckpt", required=True, help="sentence checkpoint for the other subtasks (and --nav policy)")
    ap.add_argument("--goal-ckpt", default="", help="sentence_goal checkpoint for --nav goal")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--ep0", type=int, default=0, help="demo episodes ep0 .. ep0 + episodes - 1")
    ap.add_argument("--slack", type=float, default=1.5)
    ap.add_argument("--standoff", type=float, default=0.0,
                    help="controller_point: metres from the cup (one constant; the demos' value is logged per episode)")
    ap.add_argument("--nav-only", action="store_true", help="skip the subtasks after navigation")
    ap.add_argument("--plan", action="store_true", help="controller: A* on the fixture-footprint map (nav_controller)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.nav == "controller_point" and a.standoff <= 0:
        ap.error("--nav controller_point needs --standoff")
    if a.nav == "goal" and not a.goal_ckpt:
        ap.error("--nav goal needs --goal-ckpt")
    dev = a.device or default_device()
    _runner(a.ckpt, dev)
    if a.goal_ckpt:
        _runner(a.goal_ckpt, dev)
    ds = composite_dir(a.task)
    cfg = json.loads((Path(a.ckpt).parent / "config.json").read_text())
    env = sim.make_env(ds, cams=list(dict.fromkeys(list(cfg.get("cams", ["left", "wrist"])) + ["left", "right"])))
    obj = NAV_TARGET_OBJ[a.task]
    commit = paths.code_commit()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in range(a.ep0 + a.shard, a.ep0 + a.episodes, a.nshards):
        t_wall = time.time()
        segs = [g for g in subtask_segments(ds, ep) if not re.search(r"task complete", g["lang"], re.I)]
        k = nav_segment(segs)
        g = segs[k]
        states, _, _ = sim.episode_extras(ds, ep)
        import pandas as pd
        df = pd.read_parquet(next(ds.glob(f"data/*/episode_{ep:06d}.parquet")), columns=["observation.state", "action"])
        st_demo, ac_demo = np.stack(df["observation.state"].to_list()), np.stack(df["action"].to_list())
        t_end = g["start"] + g["len"] - 1
        goal = np.array([st_demo[t_end, 0], st_demo[t_end, 1], yaw_of(st_demo[t_end, 3:7])])
        obs = restore(env, ds, ep, g["start"])
        labeler = get_labeler_for(env)
        hist = []
        steps = 0

        def hook(e, t, b=0):
            if labeler:
                hist.append(labeler.per_step(e, b + t))
        cup = np.asarray(env.sim.data.body_xpos[env.obj_body_id[obj]]).copy()
        demo_standoff = float(np.linalg.norm(cup[:2] - goal[:2]))
        limit = int(a.slack * g["len"])
        t0 = time.time()
        if a.nav == "replay":
            n = 0
            for act in sim.lerobot_to_env_action(ac_demo[g["start"]:g["start"] + g["len"]]):
                obs, _, _, _ = env.step(act)
                n += 1
                hook(env, n)
            nav_steps = n
        elif a.nav in ("policy", "goal"):
            ck = a.ckpt if a.nav == "policy" else a.goal_ckpt
            cmd = {"goal_world": goal.tolist()} if a.nav == "goal" else None
            r = run_skill(env, g["lang"], max_seconds=limit / 20, checkpoint=ck, task="NavigateKitchen", obs=obs,
                          on_step=hook, device=dev, command=cmd, stop_on_success=False)
            obs, nav_steps = r["obs"], r["steps"]
        else:
            if a.nav == "controller_pose":
                r = navigate(env, goal_pose=goal, max_steps=limit, obs=obs, stop_on_success=False, on_step=hook,
                             plan=a.plan)
            else:
                r = navigate(env, target=cup, standoff=a.standoff, max_steps=limit, obs=obs,
                             stop_on_success=False, on_step=hook, plan=a.plan)
            obs, nav_steps = r["obs"], r["steps"]
        nav_s = time.time() - t0
        st = sim.state16(obs)
        f = goal_features(st[0:2], yaw_of(st[3:7]), goal[:2], goal[2])
        dist, cosv = float(f[4]), float(f[3])
        reached = int(dist <= 0.2 and cosv >= 0.98)
        steps = nav_steps
        success = bool(env._check_success())
        if not a.nav_only:
            for sg in segs[k + 1:]:
                at = atomic_for(sg["name"], sg["lang"])
                r = run_skill(env, sg["lang"], max_seconds=a.slack * sg["len"] / 20, checkpoint=a.ckpt, task=at,
                              obs=obs, on_step=lambda e, t, b=steps: hook(e, t, b), device=dev)
                obs, steps = r["obs"], steps + r["steps"]
                success = success or r["grading_only"]["success"]
                if success:
                    break
        prog = progress(labeler, hist, env) if hist else ""
        row = {"task": a.task, "episode": ep, "seed": ep, "success": int(success),
               "seconds": round(time.time() - t_wall, 1), "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
               "cost_usd": 0, "code_commit": commit, "run_id": f"nav_segment_{a.nav}{'_plan' if a.plan else ''}", "nav": a.nav, "plan": int(a.plan),
               "checkpoint": a.goal_ckpt if a.nav == "goal" else a.ckpt, "nav_start_frame": g["start"],
               "demo_nav_steps": g["len"], "nav_steps": nav_steps, "nav_seconds": round(nav_s, 2),
               "reached": reached, "final_dist_m": round(dist, 3), "final_cos": round(cosv, 4),
               "demo_cup_dist_m": round(demo_standoff, 3), "progress": prog, "steps": steps}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"NAVSEG {a.task} nav={a.nav}: reached {sum(r['reached'] for r in rows)}/{len(rows)}, "
          f"success {sum(r['success'] for r in rows)}/{len(rows)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
