"""Seam data: teach the policy to bring itself back after a step (research journal Nov 30; docs/varied_starts.md,
"Next if segments are not enough").

The chain ladders (policy/ladder.py) show that step 2 almost never works without a reset after a passed step 1
(1/64 for fs_mse_sentence_all18 300k, 2/59 after the composite fine-tune), and works 16/61 after a scripted
Cartesian home. This module records the scripted home as a demonstration, under the NEXT step's sentence, so a
fine-tuned policy can learn to do the homing itself.

collect: on collection seeds (6000+, never the ladder test seeds 2000-2094 or the evaluation seeds 1000-1099), for a
chain (cab, sink, fix):
  1. reset the chain's scene (ladder.build_chain); run step 1 with the policy (gated, its full budget);
  2. pass or fail, drive the gripper to the step-2 task's demo frame-0 pose (policy/home_poses.json) with the
     proportional Cartesian controller of policy/homing.py, gripper open, recording every simulator step
     (left, right, wrist images as JPEG q95, the 16-number state, the executed 12-number LeRobot action). The arm
     action is clipped to the step-2 task's action q01..q99 (the init checkpoint's norm_stats.json), so the
     recorded motion stays inside the demos' normalized range (unclipped homing turns the wrist at up to 0.5 rad
     per step, about 2 to 4 times the demos' q99). No settle steps are recorded (still frames at home would teach
     "stand still" where the demos start moving). Homing stops within 1 cm and 0.05 rad, or at --home-cap steps;
     a capped homing is not saved (it ends far from home, journal Nov 29 18:50);
  3. run step 2 with the policy from the homed state, recording it too (budget: the task horizon minus the homing
     steps, as gated_home). If step 2 passes, its frames are appended to the homing frames ("home then do");
     otherwise only the homing frames are saved.
One npz per saved seed under <out>/<step-2 task>/seed<seed>_<chain>.npz (policy/self_collect.py's episode format,
so `python -m policy.self_collect build --task <step-2 task> --tag <tag>` turns them into the virtual task
<step-2 task>__self_<tag> that train.py reads with --self-tasks, with the step-2 task's statistics). One CSV row
per seed, saved or not.

    python -m policy.seam_collect --ckpt CK --chain cab --seed0 6000 --episodes 96 --shard 0 --nshards 12 --out RAW
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from policy import homing, ladder, paths, sim
from policy.self_collect import REC_CAMS, save_episode, snap

PROTECTED = (range(1000, 1100), range(2000, 2095), range(5000, 5100))   # eval, ladder test, unsure calibration
ARM = slice(5, 11)                    # LeRobot action entries: arm position delta (5:8), rotation delta (8:11)
MIN_RANGE = 0.1                       # never clip an arm entry below +-0.1 (a dimension the demos barely use)
COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction", "chain", "valid",
        "invalid_reason", "step1_task", "step1_success", "step1_steps", "step2_task", "home_steps", "home_from_cm",
        "home_from_deg", "home_err_cm", "home_err_deg", "home_cap", "prev_kept", "step2_success", "step2_steps",
        "kind", "frames", "saved"]


def arm_limits(norm_stats: dict, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-entry (lo, hi) for the 6 arm action entries: the task's action q01 / q99, widened to include 0 and at
    least +-MIN_RANGE."""
    a = norm_stats["per_task"][task]["action"]
    lo = np.minimum(np.asarray(a["q01"], float)[ARM], -MIN_RANGE)
    hi = np.maximum(np.asarray(a["q99"], float)[ARM], MIN_RANGE)
    return lo, hi


def seam_home_action(st, pose: dict, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """homing.home_action toward `pose`, gripper open, arm entries clipped to [lo, hi]."""
    a = homing.home_action(st, pose["pos"], pose["quat"], homing.GRIP_OPEN)
    a[ARM] = np.clip(a[ARM], lo, hi)
    return a


def at_pose(st, pose: dict, tol: float = 0.01, rot_tol: float = 0.05) -> bool:
    e_p, e_r = homing.pose_error(st, pose["pos"], pose["quat"])
    return bool(np.linalg.norm(e_p) <= tol and np.linalg.norm(e_r) <= rot_tol)


def check_seeds(seeds) -> None:
    bad = [s for s in seeds if any(s in r for r in PROTECTED)]
    if bad:
        raise SystemExit(f"seeds {bad[:5]} are evaluation, ladder-test or calibration seeds; use 6000+")


class Recorder:
    def __init__(self):
        from policy.extract_frames import encode_jpeg
        self._enc = encode_jpeg
        self.states, self.actions, self.jpegs = [], [], {c: [] for c in REC_CAMS}

    def add(self, obs: dict, a_lr: np.ndarray) -> None:
        self.states.append(sim.state16(obs))
        self.actions.append(np.asarray(a_lr, np.float64))
        for c, im in zip(REC_CAMS, sim.images(obs, list(REC_CAMS))):
            self.jpegs[c].append(self._enc(im, 95))

    def __len__(self) -> int:
        return len(self.states)


def record_home(env, obs: dict, pose: dict, lo, hi, rec: Recorder, cap: int) -> tuple[dict, dict]:
    """Drive the gripper to `pose` (clipped proportional Cartesian control), recording each step."""
    st = sim.state16(obs)
    e_p0, e_r0 = homing.pose_error(st, pose["pos"], pose["quat"])
    n = 0
    while n < cap and not at_pose(st, pose):
        a = seam_home_action(st, pose, lo, hi)
        rec.add(obs, a)
        obs = env.step(sim.lerobot_to_env_action(a))[0]
        n += 1
        st = sim.state16(obs)
    e_p, e_r = homing.pose_error(st, pose["pos"], pose["quat"])
    return obs, {"home_steps": n, "home_cap": int(n >= cap and not at_pose(st, pose)),
                 "home_from_cm": round(100 * float(np.linalg.norm(e_p0)), 1),
                 "home_from_deg": round(float(np.degrees(np.linalg.norm(e_r0))), 1),
                 "home_err_cm": round(100 * float(np.linalg.norm(e_p)), 2),
                 "home_err_deg": round(float(np.degrees(np.linalg.norm(e_r))), 2)}


def record_step(env, runner, step, obs: dict, budget: int, rec: Recorder, execute: int = 8) -> tuple[bool, int, dict]:
    """Run one ladder step with the policy (gated: stop at the step's check), recording each step."""
    runner.set_task(step.task, step.sentence)
    t = 0
    while t < budget:
        chunk = snap(np.asarray(runner.act(obs))[:execute])
        for a_lr in chunk:
            rec.add(obs, a_lr)
            obs = env.step(sim.lerobot_to_env_action(a_lr))[0]
            t += 1
            if step.check(env):
                return True, t, obs
            if t >= budget:
                break
    return bool(step.check(env)), t, obs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--chain", required=True, choices=sorted(ladder.CHAINS))
    ap.add_argument("--seed0", type=int, default=6000)
    ap.add_argument("--episodes", type=int, default=96)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--home-cap", type=int, default=200)
    ap.add_argument("--no-step2", action="store_true", help="record the homing only")
    ap.add_argument("--seam", type=int, default=1, choices=[1, 2],
                    help="1: the seam after step 1 (default). 2 (research D4): run step 1 (its effect set by the "
                         "simulator if the policy misses), home without recording, run step 2, then record the home "
                         "toward step 3 under step 3's sentence, and step 3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--note", default="seamcollect")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    from policy.eval import PolicyRunner
    seeds = [a.seed0 + i for i in range(a.shard, a.episodes, a.nshards)]
    check_seeds(seeds)
    runner = PolicyRunner(a.ckpt, device=a.device)            # load before the env (Mac render note in run_skill)
    ns = json.loads((Path(a.ckpt).parent / "norm_stats.json").read_text())
    base, tasks = ladder.CHAINS[a.chain]
    env = ladder.make_env(base, sorted(set(runner.cams) | set(REC_CAMS)))
    out = Path(a.out)
    (out / "csv").mkdir(parents=True, exist_ok=True)
    tag = "" if a.seam == 1 else f"_seam{a.seam}"
    csv_p = out / "csv" / f"{a.chain}{tag}_s{a.seed0}_shard{a.shard}.csv"
    done = {int(r["seed"]) for r in csv.DictReader(open(csv_p))} if csv_p.exists() else set()
    f = open(csv_p, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if not done and csv_p.stat().st_size == 0:
        w.writeheader()
    commit = paths.code_commit()
    import re
    m = re.search(r"ckpt_(\d+)", a.ckpt)
    for seed in seeds:
        if seed in done:
            continue
        t0 = time.time()
        torch.manual_seed(seed)
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        steps, why = ladder.build_chain(env, a.chain, obs)
        row = dict(task=f"seam_{a.chain}", episode=seed - a.seed0, seed=seed, success=0, llm_calls=0, input_tokens=0,
                   output_tokens=0, cost_usd=0, code_commit=commit, checkpoint_step=int(m.group(1)) if m else "",
                   format=runner.format, run_id=a.note, chain=a.chain, valid=int(steps is not None),
                   invalid_reason=why, step1_task=tasks[a.seam - 1], step2_task=tasks[a.seam], saved="", frames=0,
                   kind="")
        if steps is None:
            row.update(steps=0, seconds=round(time.time() - t0, 2))
            w.writerow(row); f.flush()
            continue
        obs = ladder.refresh(env)
        n0 = 0
        for k, s in enumerate(steps[:a.seam - 1]):     # seam 2: earlier steps, not recorded
            ok, _, n, obs, _ = ladder.run_segment(env, runner, s, obs, paths.horizon(s.task), gated=True)
            n0 += n
            if not ok and s.pre is not None:
                s.pre(env)
                obs = ladder.refresh(env)
            obs, h = ladder.home_arm(env, obs, steps[k + 1])
            n0 += h["home_steps"]
        s1, s2 = steps[a.seam - 1], steps[a.seam]
        row["instruction"] = f"{s1.sentence} | {s2.sentence}"
        ok1, _, n1, obs, _ = ladder.run_segment(env, runner, s1, obs, paths.horizon(s1.task), gated=True)
        rec = Recorder()
        lo, hi = arm_limits(ns, s2.task)
        obs, hr = record_home(env, obs, homing.home_pose(s2.task), lo, hi, rec, a.home_cap)
        row.update(step1_success=int(ok1), step1_steps=n1, prev_kept=int(bool(s1.check(env))), **hr)
        n_home = len(rec)
        ok2, n2 = False, 0
        if not hr["home_cap"] and not a.no_step2:
            ok2, n2, obs = record_step(env, runner, s2, obs, max(paths.horizon(s2.task) - n_home, 1), rec)
        row.update(step2_success=int(ok2), step2_steps=n2, success=int(ok1 and ok2), steps=n0 + n1 + n_home + n2)
        if not hr["home_cap"] and n_home > 0:
            n_keep = len(rec) if ok2 else n_home
            rec.states, rec.actions = rec.states[:n_keep], rec.actions[:n_keep]
            rec.jpegs = {c: v[:n_keep] for c, v in rec.jpegs.items()}
            d = out / s2.task
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"seed{seed:06d}_{a.chain}{tag}.npz"
            save_episode(p, rec.states, rec.actions, rec.jpegs, s2.sentence, seed, s2.task)
            row.update(saved=p.name, frames=n_keep, kind="home_do" if ok2 else "home")
        row["seconds"] = round(time.time() - t0, 2)
        w.writerow(row); f.flush()
        print(json.dumps({k: row[k] for k in ("chain", "seed", "step1_success", "home_steps", "home_cap",
                                              "step2_success", "kind", "frames", "seconds")}), flush=True)
    env.close()
    f.close()


if __name__ == "__main__":
    main()
