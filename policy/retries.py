"""Scripted (no LLM) retries on the 18 atomic tasks: PROPOSALS items 1, B3 and 4 (Nov 29).

A privileged success check (`env._check_success()`, simulator ground truth) decides whether to retry.
That is the grading signal used as an ORACLE: these numbers are an upper bound for a retry loop whose
check is perfect, not an agent result.

The policy (fs_mse_sentence_all18, MSE objective, z0 = 0) is deterministic and memoryless: it sees only
the current images and state. So re-sending the same sentence from where the arm stopped changes nothing
except time. Three ways to retry:

* `here`:   re-command from where the arm is (equals simply running longer);
* `home`:   open the gripper and drive the hand back to its pose at reset with a scripted proportional
            controller (real control steps, counted against the budget), then re-command;
* `jitter`: re-command from where the arm is, adding small Gaussian noise (sigma in action units, about
            sigma x 5 cm per step on position) to the policy's hand actions for the rest of the episode
            (B3; resampling the policy's noise is not possible for an MSE checkpoint).

Two time budgets:

* `H`:  the task horizon in total, as the baseline; each try is at most ceil(H/3) steps.
* `3H`: each try gets a full horizon (3 x H in total): the retry ceiling, labeled extra robot time.

To save simulation, variants branch from a saved simulator state: try 1 (ceil(H/3) steps) is run once,
then each H-budget variant restarts from that state; `here` within H is continued to H, and the 3H
variants branch from the state at H. Conditions written per (task, seed):

    try1_third  single try of ceil(H/3) steps
    here_H      continue to H (= the baseline, up to chunk alignment)
    home_H / jitter_H                       3 tries within H
    here_3H / home_3H / jitter_3H           3 tries of H each

For OpenDrawer / OpenCabinet each row also records the door or drawer open fraction (privileged state,
grading only; success needs 0.95 for drawers, 0.90 for every cabinet door) after try 1 and at the end
(item 4, finish-the-job).

    python -m policy.retries --ckpt CKPT --tasks OpenDrawer --episodes 50 --out results/x.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path

import numpy as np

from policy import paths, sim

COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction", "condition", "budget",
        "variant", "tries", "success_try", "success_phase", "home_steps", "home_err_cm", "home_teleport", "door_after_try1",
        "door_at_H", "door_end", "jitter_sigma", "oracle"]


# ---------------------------------------------------------------- simulator snapshot / restore

def _ctrl_objects(env):
    out = []
    for r in env.robots:
        out += list(getattr(r, "part_controllers", {}).values())
        g = getattr(r, "gripper", None)
        out += list(g.values()) if isinstance(g, dict) else ([g] if g is not None else [])
    return out


def snapshot(env) -> dict:
    """Simulator state plus the controllers' and grippers' own numeric state (the gripper ramps its action)."""
    objs = []
    for o in _ctrl_objects(env):
        objs.append({k: copy.deepcopy(v) for k, v in vars(o).items()
                     if isinstance(v, (np.ndarray, float, int, bool)) or v is None})
    return {"state": env.sim.get_state().flatten().copy(), "objs": objs, "timestep": getattr(env, "timestep", 0)}


def restore(env, snap: dict) -> dict:
    env.sim.set_state_from_flattened(snap["state"])
    env.sim.forward()
    for o, d in zip(_ctrl_objects(env), snap["objs"]):
        for k, v in d.items():
            setattr(o, k, copy.deepcopy(v))
    env.timestep = snap["timestep"]
    if hasattr(env, "update_state"):
        env.update_state()
    return env._get_observations(force_update=True)


# ---------------------------------------------------------------- oracle reads (grading only)

def door_fraction(env) -> float | str:
    """Open fraction of the task's drawer or doors, as the task's own success check reads it (min over doors)."""
    name = type(env).__name__
    try:
        if name == "OpenDrawer":           # success: every value of get_door_state >= 0.95
            return round(float(min(env.drawer.get_door_state(env=env).values())), 3)
        if name == "OpenCabinet":          # success: fxtr.is_open, every door joint >= 0.90
            fx = env.fxtr
            return round(float(min(fx.get_joint_state(env, fx.door_joint_names).values())), 3)
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------- control pieces

def lerobot_action(pos=(0, 0, 0), rot=(0, 0, 0), grip=-1.0) -> np.ndarray:
    a = np.zeros(12)
    a[4] = -1.0                 # arm mode (as in every demo)
    a[5:8], a[8:11], a[11] = pos, rot, grip
    return a


def go_home(env, obs, home: np.ndarray, budget: int, stats: dict) -> tuple[dict, int, bool]:
    """Open the gripper (8 steps, no motion), then drive base_to_eef pose to `home` (state16[7:14])."""
    from scipy.spatial.transform import Rotation as R
    t, success = 0, False
    for k in range(budget):
        st = sim.state16(obs)
        dp = home[0:3] - st[7:10]
        dr = (R.from_quat(home[3:7]) * R.from_quat(st[10:14]).inv()).as_rotvec()
        if k >= 8 and np.linalg.norm(dp) < 0.01 and np.linalg.norm(dr) < 0.05:
            break
        if k < 8:
            a = lerobot_action()
        else:
            a = lerobot_action(np.clip(dp / 0.05, -1, 1), np.clip(dr / 0.5, -1, 1))
        obs, _, _, _ = env.step(sim.lerobot_to_env_action(a))
        t += 1
        if env._check_success():
            success = True
            break
    st = sim.state16(obs)
    err = float(np.linalg.norm(home[0:3] - st[7:10]))
    stats["home_err_cm"] = round(100 * err, 1)
    stats["home_teleport"] = 0
    if not success and err > 0.03 and stats.get("home_q") is not None:
        # the scripted controller did not get there (contact or posture): put the arm joints back at their
        # reset values (not a physical move; flagged in the CSV)
        r = env.robots[0]
        env.sim.data.qpos[r._ref_joint_pos_indexes] = stats["home_q"]
        env.sim.data.qvel[r._ref_joint_vel_indexes] = 0.0
        env.sim.forward()
        obs = env._get_observations(force_update=True)
        stats["home_teleport"] = 1
        success = bool(env._check_success())
    return obs, t, success


def run_try(env, runner, obs, max_steps: int, rng=None, sigma: float = 0.0, execute: int = 8):
    t, success = 0, False
    while t < max_steps and not success:
        chunk = np.asarray(runner.act(obs))[:execute].copy()
        if sigma > 0:
            chunk[:, 5:11] += rng.normal(0.0, sigma, size=chunk[:, 5:11].shape)
            chunk[:, 5:11] = np.clip(chunk[:, 5:11], -1, 1)
        for a in sim.lerobot_to_env_action(chunk):
            obs, _, _, _ = env.step(a)
            t += 1
            if env._check_success():
                success = True
                break
            if t >= max_steps:
                break
    return obs, t, success


def run_tries(env, runner, obs, home, home_q, t_used: int, total: int, try_len: int, variant: str, start_try: int,
              rng, sigma: float) -> dict:
    """Tries start_try..3 from `obs`, with t_used steps already spent; stop at `total` steps."""
    t, home_steps, tele, errs = t_used, 0, 0, []

    def res(ok, k, phase, tries):
        return dict(success=int(ok), steps=t, success_try=k if ok else "", success_phase=phase if ok else "",
                    tries=tries, home_steps=home_steps, home_teleport=tele,
                    home_err_cm=max(errs) if errs else "")
    for k in range(start_try, 4):
        if t >= total:
            break
        if variant == "home":
            stats = {"home_q": home_q}
            obs, h, ok = go_home(env, obs, home, min(120, total - t), stats)
            t += h
            home_steps += h
            tele += stats["home_teleport"]
            errs.append(stats["home_err_cm"])
            if ok:
                return res(1, k, "home", k)
        n = min(try_len, total - t)
        if variant == "here" and k == start_try:
            n = total - t                         # memoryless policy: one continuous run
        obs, s, ok = run_try(env, runner, obs, n, rng=rng, sigma=sigma if variant == "jitter" else 0.0)
        t += s
        if ok:
            return res(1, k, "try", k)
        if variant == "here":
            break
    return res(0, "", "", 3 if variant != "here" else "")


def episode(env, runner, task: str, seed: int, H: int, sigma: float, budgets=("H", "3H")) -> list[dict]:
    import torch
    torch.manual_seed(seed)
    env.rng = np.random.default_rng(seed)
    obs = env.reset()
    instr = env.get_ep_meta().get("lang", "")
    runner.set_task(task, instr)
    home = sim.state16(obs)[7:14].copy()
    home_q = env.sim.data.qpos[env.robots[0]._ref_joint_pos_indexes].copy()
    L = math.ceil(H / 3)
    rows = []

    def row(cond, budget, variant, r, t0):
        rows.append(dict(condition=cond, budget=budget, variant=variant, instruction=instr,
                         seconds=round(time.time() - t0, 1), door_end=door_fraction(env), **r))

    t0 = time.time()
    obs1, s1, ok1 = run_try(env, runner, obs, L)
    door1 = door_fraction(env)
    row("try1_third", "H/3", "single", dict(success=int(ok1), steps=s1, success_try=1 if ok1 else "",
                                             success_phase="try" if ok1 else "", tries=1), t0)
    if ok1:      # every variant and budget succeeds on try 1 at the same step
        for b in budgets:
            for v in ("here", "home", "jitter"):
                row(f"{v}_{b}", b, v, dict(success=1, steps=s1, success_try=1, success_phase="try", tries=1,
                                           home_steps=0), t0)
        for r in rows:
            r["door_after_try1"] = door1
        return rows
    snap1 = snapshot(env)
    # here within H (continuation to H); its end state is the 3H branch point
    t0 = time.time()
    rH = run_tries(env, runner, obs1, home, home_q, s1, H, L, "here", 2, None, 0.0)
    doorH = door_fraction(env)
    row("here_H", "H", "here", rH, t0)
    snapH = snapshot(env) if not rH["success"] else None
    for v in ("home", "jitter"):
        t0 = time.time()
        o = restore(env, snap1)
        row(f"{v}_H", "H", v, run_tries(env, runner, o, home, home_q, s1, H, L, v, 2,
                                         np.random.default_rng(seed + 50_000), sigma), t0)
    if "3H" in budgets:
        for v in ("here", "home", "jitter"):
            t0 = time.time()
            if rH["success"]:            # done within H: the same for every 3H variant
                rows.append({**[r for r in rows if r["condition"] == "here_H"][0], "condition": f"{v}_3H",
                             "budget": "3H", "variant": v})
                continue
            o = restore(env, snapH)
            row(f"{v}_3H", "3H", v, run_tries(env, runner, o, home, home_q, H, 3 * H, H, v, 2,
                                               np.random.default_rng(seed + 60_000), sigma), t0)
    for r in rows:
        r["door_after_try1"], r["door_at_H"] = door1, doorH
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--sigma", type=float, default=0.1, help="jitter, action units (x5 cm per step on position)")
    ap.add_argument("--budgets", default="H,3H")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=0, help="override the task horizon (tests only)")
    ap.add_argument("--done-glob", default="", help="also skip (task, seed) pairs found in these CSVs (re-sharding)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    from policy.eval import PolicyRunner
    runner = PolicyRunner(args.ckpt, device=args.device)
    ck = Path(args.ckpt)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for r in csv.DictReader(open(out)):
            done.add((r["task"], int(r["seed"])))
    if args.done_glob:
        import glob
        for p in glob.glob(args.done_glob):
            if Path(p).resolve() != out.resolve():
                done |= {(r["task"], int(r["seed"])) for r in csv.DictReader(open(p))}
    new = not out.exists() or out.stat().st_size == 0      # an empty file from a killed start needs a header
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if new:
        w.writeheader()
    commit = paths.code_commit()
    for task in args.tasks:
        ds = paths.task_dir(task)
        H = args.horizon or paths.horizon(task)
        env = sim.make_env(ds, cams=sorted(set(runner.cams) | {"left", "right"}), size=256)
        for i in range(args.shard, args.episodes, args.nshards):
            seed = args.seed0 + i
            if (task, seed) in done:
                continue
            t0 = time.time()
            rows = episode(env, runner, task, seed, H, args.sigma, budgets=tuple(args.budgets.split(",")))
            for r in rows:
                w.writerow(dict(task=task, episode=i, seed=seed, llm_calls=0, input_tokens=0, output_tokens=0,
                                cost_usd=0, code_commit=commit, checkpoint_step=int(ck.stem.split("_")[-1]),
                                format=runner.format, run_id=ck.parent.name, jitter_sigma=args.sigma,
                                oracle="privileged_success_check", **r))
            f.flush()
            print(task, seed, " ".join(f"{r['condition']}={r['success']}" for r in rows),
                  f"{time.time() - t0:.0f}s", flush=True)
        env.close()
    f.close()


if __name__ == "__main__":
    main()
