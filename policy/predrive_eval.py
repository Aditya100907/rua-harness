"""Standing orders "Framing", test 2: drive the base to the demo-start offset from the fixture before the policy call,
single-step tasks, new kitchens (RUA_SCENES), no retraining.

Modes (one CSV row per episode, same env and seeds in every mode):
  plain   stock reset, policy called at once (the baseline, rerun on the same scene set).
  seen    before the call, policy/base_seen.py place_base_seen: the pointing model finds the task's anchor
          (OpenDrawer handle, TurnOnMicrowave button, PickPlaceCounterToCabinet the object: the cabinet is out of the pointer's view at reset) in the
          images, depth gives its 3D point and the fixture front's facing, and the base drives so the anchor sits at
          its perceived stock-reset offset in target kitchens (policy/ladder_seen_offsets.json). Images, depth,
          camera poses, base odometry and the sentence only.
  oracle  ORACLE upper bound: the same drive with the goal from the fixture's simulator pose at its stock-reset
          offset (base_seen.oracle_goal).
After a drive the arm is homed (Cartesian, as the ladder) and the drawer sentence names the side the drawer is on
now (seen: from the seen point; oracle: from the fixture pose). Drive and homing steps count against the horizon.
The oracle goal and the fixture offset before / after are logged in every mode for grading only.

    RUA_SCENES=new_layout python -m policy.predrive_eval --ckpt CKPT --pointer PTR --mode seen --task OpenDrawer \
        --seed0 1000 --episodes 50 --out x.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import time
from pathlib import Path

import numpy as np

from policy import paths, sim

COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction", "mode", "scenes",
        "model_seconds", "pre_steps", "nav_steps", "search_steps", "looks", "nav_reason", "nav_err_m",
        "goal_err_cm", "goal_err_deg", "seen_conf", "seen_cam", "facing_ok", "refined", "off_goal", "off_before",
        "off_after", "oracle_goal_dist_cm", "home_steps", "lang_stock"]


def _off(obs, fx) -> str:
    from policy import ladder_home
    x, y, w = ladder_home.fixture_offset(obs, fx)
    return f"{x:.2f}/{y:.2f}/{np.degrees(w):.0f}"


def predrive(env, obs: dict, task: str, lang: str, mode: str, pointer=None) -> tuple[dict, dict, str]:
    """Returns (obs, cost, sentence)."""
    from policy import base_seen, ladder
    from policy.nav_controller import navigate
    fx = getattr(env, base_seen.SPEC[task][0])
    og = base_seen.oracle_goal(task, obs, fx)                      # grading only (and the oracle mode's goal)
    bxy, byaw = base_seen.base_pose(obs)
    cost = {"off_before": _off(obs, fx),
            "oracle_goal_dist_cm": round(100 * float(np.linalg.norm(og[:2] - bxy)), 1),
            "nav_steps": 0, "pre_steps": 0, "home_steps": 0, "nav_reason": "-"}
    sentence = lang
    if mode == "plain":
        cost["off_after"] = cost["off_before"]
        return obs, cost, sentence
    if mode == "seen":
        obs, c = base_seen.place_base_seen(env, obs, task, lang, pointer, fx=fx)
        cost.update({k: c[k] for k in ("nav_steps", "search_steps", "looks", "nav_reason", "nav_err_m", "goal_err_cm",
                                       "goal_err_deg", "seen_conf", "seen_cam", "facing_ok", "refined", "off_goal")})
        side = c.get("seen_side")
    elif mode == "oracle":
        r = navigate(env, goal_pose=og, max_steps=base_seen.NAV_MAX_STEPS, obs=obs, stop_on_success=False,
                     unstick=True, gripper=-1.0)
        obs = r["obs"]
        cost.update(nav_steps=r["steps"], nav_reason=r["reason"], nav_err_m=r.get("final_goal_dist_m", ""),
                    goal_err_cm=0.0, goal_err_deg=0.0)
        bxy, byaw = base_seen.base_pose(obs)
        side = "left" if base_seen.to_robot(bxy, byaw, np.asarray(fx.pos, float))[1] > 0 else "right"
    else:
        raise ValueError(mode)
    if cost["nav_steps"]:
        obs, hr = ladder.home_arm(env, obs)
        cost["home_steps"] = hr["home_steps"]
    cost["pre_steps"] = cost["nav_steps"] + cost["home_steps"]
    cost["off_after"] = _off(obs, fx)
    if task == "OpenDrawer" and side and re.search(r"\b(left|right)\b", lang):
        sentence = re.sub(r"\b(left|right)\b", side, lang, count=1)
    return obs, cost, sentence


def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pointer", default="")
    ap.add_argument("--mode", required=True, choices=["plain", "seen", "oracle"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--note", default="predrive")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from policy.eval import PolicyRunner, run_episode
    runner = PolicyRunner(a.ckpt, device=a.device)        # before the env (Mac render note in run_skill)
    pointer = None
    if a.mode == "seen":
        from policy.pointer import Pointer
        pointer = Pointer(a.pointer, device=a.device)
    env = sim.make_env(paths.task_dir(a.task), cams=sorted(set(runner.cams) | {"left", "right", "wrist"}), size=256,
                       depth=True)
    m = re.search(r"ckpt_(\d+)", a.ckpt)
    step_ckpt = str(int(m.group(1))) if m else ""
    commit = paths.code_commit()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {int(r["seed"]) for r in csv.DictReader(open(out))} if out.exists() else set()
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if new:
        w.writeheader()
    H = paths.horizon(a.task)
    for i in range(a.shard, a.episodes, a.nshards):
        seed = a.seed0 + i
        if seed in done:
            continue
        t0 = time.time()
        torch.manual_seed(seed)
        runner.noise_rng = np.random.default_rng(seed + 31)
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        lang = env.get_ep_meta().get("lang", "")
        obs, cost, sentence = predrive(env, obs, a.task, lang, a.mode, pointer)
        cmd = runner.set_task(a.task, sentence, env=env, cmd_opts={}, rng=np.random.default_rng(seed + 7))
        r = run_episode(env, a.task, seed, lambda o, t: runner.act(o), max(H - cost["pre_steps"], 1), reset_obs=obs)
        row = dict(task=a.task, episode=i, seed=seed, success=r["success"], seconds=round(time.time() - t0, 2),
                   llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0, code_commit=commit,
                   checkpoint_step=step_ckpt, format=runner.format, run_id=a.note, steps=r["steps"] + cost["pre_steps"],
                   instruction=cmd.get("text", sentence), mode=a.mode,
                   scenes=os.environ.get("RUA_SCENES") or os.environ.get("RUA_SPLIT") or "target",
                   model_seconds=r["model_seconds"], lang_stock=lang, **cost)
        w.writerow(row)
        f.flush()
        print({k: row.get(k) for k in ("task", "seed", "mode", "success", "pre_steps", "goal_err_cm", "goal_err_deg",
                                       "off_before", "off_after", "instruction")}, flush=True)


if __name__ == "__main__":
    main()
