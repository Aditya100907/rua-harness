"""Hand-off test: start the policy from mid-task and perturbed states, not only clean starts.

In the system, the agent hands the arm to the policy wherever it left it: part way through a task,
or after its own manual moves. This script measures how the policy copes. Each episode restores a
demo's saved simulator state (extras/episode_*/states.npz) at a fraction of the demo, optionally
moves the arm off the demo path with the arm controller (as an agent's manual move would), then
runs the policy for the rest of the task's horizon (horizon minus the demo frames already used).

Conditions (one per --conditions entry):
  start        the demo's first frame (the usual demo-scene evaluation)
  midNN        frame NN% of the demo, arm and objects as the demo had them (gripper may hold the object)
  pertNN       frame NN%, then the gripper moved 5 to 20 cm in a random direction (z >= -0.3 of the unit
               vector), gripper command held as the demo had it
  agent        frame 0, then the arm moved to where HexaShell's agent left it before a run_skill call
               (arm position and orientation relative to the base, from --agent-offsets; the agent's base
               moves are not reproduced)
  <cond>_home  any of the above, then the arm homed to the task's demo frame-0 pose (policy/homing.py) before
               the policy starts; the homing steps count against the horizon (--home-steps, --home-grip,
               --home-lift)
With --replay the demo's own recorded actions are played from the restore point instead of the policy
(the replay test for mid-task restores; perturbed conditions are not meaningful there).

    python -m policy.handoff --ckpt CK --tasks OpenDrawer --demo-scenes runs/smoke_heldout50.json \
        --conditions start mid50 pert50 --episodes 50 --out results/x.csv
    python -m policy.handoff agent-offsets --root HexaShell_bench/results/agent_plus_policy_pretrain --out o.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from policy import paths, sim

POS_SCALE, ROT_SCALE = 0.05, 0.5      # OSC_POSE output_max (dataset controller config): metres, radians per unit


def restore(env, ds: Path, ep: int, t0: int) -> dict:
    obs = sim.reset_to_episode(env, ds, ep)
    if t0 > 0:
        states = sim.episode_extras(ds, ep)[0]
        env.sim.set_state_from_flattened(states[t0])
        env.sim.forward()
        if hasattr(env, "update_state"):
            env.update_state()
        obs = env._get_observations(force_update=True)
    return obs


def eef_in_base(obs: dict):
    """Gripper position [3] and rotation (scipy Rotation) in the robot base frame."""
    from scipy.spatial.transform import Rotation as R
    st = sim.state16(obs)
    return st[7:10].copy(), R.from_quat(st[10:14])


def move_arm(env, obs: dict, d_pos: np.ndarray, hold: np.ndarray, d_rot=None, max_steps: int = 100,
             tol: float = 0.01, settle: int = 10) -> tuple[dict, int, float]:
    """Drive the gripper by d_pos (base frame, metres) and optionally rotate by d_rot (scipy Rotation, applied
    in the base frame) with the arm controller. `hold` is a LeRobot-order action whose gripper and control-mode
    entries are kept. Returns (obs, steps, remaining position error in metres)."""
    p0, r0 = eef_in_base(obs)
    goal_p = p0 + d_pos
    goal_r = (d_rot * r0) if d_rot is not None else r0
    steps, still = 0, 0
    while steps < max_steps + settle and still < settle:
        p, r = eef_in_base(obs)
        e_p = goal_p - p
        e_r = (goal_r * r.inv()).as_rotvec()
        a = np.array(hold, dtype=np.float64).copy()
        a[0:4] = 0.0                                                   # no base motion
        a[5:11] = 0.0
        if steps < max_steps and (np.linalg.norm(e_p) > tol or np.linalg.norm(e_r) > 0.05):
            a[5:8] = np.clip(e_p / POS_SCALE, -1, 1)
            a[8:11] = np.clip(e_r / ROT_SCALE, -1, 1)
        else:
            still += 1                                                 # settle in place
        obs, _, _, _ = env.step(sim.lerobot_to_env_action(a))
        steps += 1
    p, _ = eef_in_base(obs)
    return obs, steps, float(np.linalg.norm(goal_p - p))


def random_offset(rng: np.random.Generator, lo: float = 0.05, hi: float = 0.20) -> np.ndarray:
    while True:
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        if v[2] >= -0.3:
            return v * rng.uniform(lo, hi)


def parse_condition(c: str) -> tuple[str, float]:
    if c.endswith("_home"):
        c = c[:-len("_home")]
    if c == "start":
        return "mid", 0.0
    if c == "agent":
        return "agent", 0.0
    for k in ("mid", "pert"):
        if c.startswith(k):
            return k, int(c[len(k):]) / 100.0
    raise ValueError(f"unknown condition {c}")


# ------------------------------------------------------------------ agent hand-off offsets
def agent_offsets(root: Path) -> list[dict]:
    """Arm pose relative to the base where HexaShell's agent handed over (each run_skill call after at least
    one agent motion step), as offsets from the arm's start pose. states.jsonl logs only the agent's own
    motion steps (run_skill steps are not in it), so the hand-off state is the last agent step before the call."""
    from scipy.spatial.transform import Rotation as R
    out = []
    for f in sorted(Path(root).glob("*/*/events.jsonl")):
        d = f.parent
        if not (d / "states.jsonl").exists():
            continue
        ev = [json.loads(l) for l in open(f)]
        st = [json.loads(l) for l in open(d / "states.jsonl")]
        so = [e for e in ev if e["kind"] == "sim_open"]
        if not so or not st:
            continue
        task = so[0]["facts"]["task"]
        start_T = np.asarray(so[0]["start"]["tcp"])

        def rel(s):
            bx, by, th = s["base"]
            Rb = R.from_euler("z", th)
            p = Rb.inv().apply(np.asarray(s["tcp"]) - np.array([bx, by, 0.0]))
            return p, Rb.inv() * R.from_rotvec(s["rotvec"])
        p_start, r_start = start_T[:3, 3], R.from_matrix(start_T[:3, :3])
        n_agent = 0
        for e in ev:
            r = e.get("result") if isinstance(e.get("result"), dict) else {}
            if e["kind"] == "run_skill":
                if n_agent > 0:
                    s = st[min(n_agent, len(st)) - 1]
                    p, rot = rel(s)
                    d_rot = rot * r_start.inv()
                    out.append(dict(run=d.parent.name, episode=d.name, task=task, agent_steps=n_agent,
                                    d_pos=(p - p_start).round(4).tolist(), d_rotvec=d_rot.as_rotvec().round(4).tolist(),
                                    d_cm=round(100 * float(np.linalg.norm(p - p_start)), 1),
                                    d_deg=round(float(np.degrees(d_rot.magnitude())), 1),
                                    base_moved_cm=round(100 * float(np.hypot(*s["base"][:2])), 1),
                                    base_turn_deg=round(float(np.degrees(abs(s["base"][2]))), 1),
                                    width=s.get("width"), skill_success=(e.get("grading_only") or {}).get("success")))
            elif r.get("steps") and not e.get("dry_run") and r.get("moved", True):
                n_agent += int(r["steps"])
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def summarize(files: list[str]) -> None:
    """Success per run, task and condition (episodes already successful at the restore point left out)."""
    from collections import defaultdict
    rows = [r for f in files for r in csv.DictReader(open(f))]
    g = defaultdict(list)
    for r in rows:
        g[(r["run_id"], r["task"], r["condition"])].append(r)
        g[(r["run_id"], "ALL", r["condition"])].append(r)
    print("| run | task | condition | success | % [95% CI] | already done | median offset cm |")
    print("|---|---|---|---|---|---|---|")
    for (run, task, cond), rs in sorted(g.items()):
        done = sum(int(r["already_success"]) for r in rs)
        rs2 = [r for r in rs if r["already_success"] != "1"]
        k, n = sum(int(r["success"]) for r in rs2), len(rs2)
        lo, hi = wilson(k, n)
        off = [float(r["pert_achieved_cm"]) for r in rs2 if r.get("pert_achieved_cm")]
        print(f"| {run} | {task} | {cond} | {k}/{n} | {100 * k / max(n, 1):.1f} [{lo:.0f}, {hi:.0f}] | {done} | "
              f"{np.median(off):.1f} |" if off else
              f"| {run} | {task} | {cond} | {k}/{n} | {100 * k / max(n, 1):.1f} [{lo:.0f}, {hi:.0f}] | {done} | |")


# ------------------------------------------------------------------ main
COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction",
        "condition", "frac", "demo_episode", "demo_len", "t0", "horizon_left", "already_success", "state_err0",
        "grip_closed0", "pert_target_cm", "pert_achieved_cm", "pert_rot_deg", "pert_steps", "pert_err_cm",
        "agent_source", "mode", "home_steps", "home_from_cm", "home_from_deg", "home_err_cm", "home_err_deg",
        "home_grip"]


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "summarize":
        summarize(argv[1:])
        return
    if argv and argv[0] == "agent-offsets":
        ap = argparse.ArgumentParser()
        ap.add_argument("--root", required=True)
        ap.add_argument("--out", required=True)
        a = ap.parse_args(argv[1:])
        rows = agent_offsets(Path(a.root))
        Path(a.out).write_text(json.dumps(rows, indent=1))
        print(f"{len(rows)} hand-offs -> {a.out}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--replay", action="store_true", help="play the demo's recorded actions from the restore point")
    ap.add_argument("--tasks", nargs="+", default=paths.SMOKE_TASKS)
    ap.add_argument("--demo-scenes", required=True, help="JSON task -> demo episode ids")
    ap.add_argument("--conditions", nargs="+", default=["start", "mid25", "mid50", "mid75", "pert0", "pert50"])
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--agent-offsets", default="", help="JSON from `agent-offsets`")
    ap.add_argument("--pert-lo", type=float, default=0.05)
    ap.add_argument("--pert-hi", type=float, default=0.20)
    ap.add_argument("--home-steps", type=int, default=100, help="_home conditions: most motion steps")
    ap.add_argument("--home-grip", default="open", help="_home conditions: open, keep or close")
    ap.add_argument("--home-lift", type=float, default=0.0, help="_home conditions: raise this far (m) first")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import torch
    from policy.eval import PolicyRunner, run_episode
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runner, step, run_id, fmt = None, "", "replay", ""
    if not args.replay:
        runner = PolicyRunner(args.ckpt, device=dev)
        fmt = runner.format
        ck = Path(args.ckpt)
        step = int(ck.stem.split("_")[-1]) if ck.stem.startswith("ckpt_") else ""
        run_id = ck.parent.name
    scenes = json.loads(Path(args.demo_scenes).read_text())
    offs = json.loads(Path(args.agent_offsets).read_text()) if args.agent_offsets else []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    done = set() if new else {(r["task"], r["condition"], int(r["episode"])) for r in csv.DictReader(open(out))}
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if new:
        w.writeheader()
    commit = paths.code_commit()
    cams = runner.cams if runner else ["left", "right"]
    from policy.data import load_task_table
    for task in args.tasks:
        ds = paths.task_dir(task)
        H = paths.horizon(task)
        tb = load_task_table(task)
        env = sim.make_env(ds, cams=sorted(set(cams) | {"left", "right"}), size=256)
        eps = scenes[task]
        task_offs = [o for o in offs if o["task"] == task] or offs
        for cond in args.conditions:
            kind, frac = parse_condition(cond)
            n_ok = n_run = 0
            for i in range(args.shard, args.episodes, args.nshards):
                if (task, cond, i) in done:          # resume: a rerun after a crash skips finished episodes
                    continue
                ep = eps[i % len(eps)]
                seed = args.seed0 + i
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed * 7 + 13)
                n = int(tb["lens"][ep]); g0 = int(tb["starts"][ep])
                t0 = int(round(frac * (n - 1)))
                obs = restore(env, ds, ep, t0)
                rec = tb["states"][g0 + t0]
                row = dict(condition=cond, frac=frac, demo_episode=ep, demo_len=n, t0=t0,
                           state_err0=round(float(np.abs(sim.state16(obs)[7:] - rec[7:]).max()), 4),
                           grip_closed0=int(tb["actions"][g0 + t0][11] > 0), mode="replay" if args.replay else "policy")
                hold = tb["actions"][g0 + t0].copy()
                if kind == "pert":
                    d = random_offset(rng, args.pert_lo, args.pert_hi)
                    p_before, _ = eef_in_base(obs)
                    obs, k, e = move_arm(env, obs, d, hold)
                    p_after, _ = eef_in_base(obs)
                    row.update(pert_target_cm=round(100 * np.linalg.norm(d), 1), pert_steps=k,
                               pert_achieved_cm=round(100 * float(np.linalg.norm(p_after - p_before)), 1),
                               pert_err_cm=round(100 * e, 1))
                elif kind == "agent":
                    from scipy.spatial.transform import Rotation as R
                    o = task_offs[i % len(task_offs)]
                    p_before, _ = eef_in_base(obs)
                    obs, k, e = move_arm(env, obs, np.asarray(o["d_pos"]), hold, d_rot=R.from_rotvec(o["d_rotvec"]),
                                         max_steps=150)
                    p_after, _ = eef_in_base(obs)
                    row.update(pert_target_cm=o["d_cm"], pert_rot_deg=o["d_deg"], pert_steps=k,
                               pert_achieved_cm=round(100 * float(np.linalg.norm(p_after - p_before)), 1),
                               pert_err_cm=round(100 * e, 1), agent_source=f"{o['run']}/{o['episode']}")
                home_used = 0
                if cond.endswith("_home"):
                    from policy import homing
                    box = {"obs": obs}

                    def _step(a12):
                        box["obs"] = env.step(sim.lerobot_to_env_action(a12))[0]
                        return True
                    hr = homing.drive_home(_step, lambda: sim.state16(box["obs"]), homing.home_pose(task),
                                           grip=args.home_grip, lift=args.home_lift, max_steps=args.home_steps)
                    obs = box["obs"]
                    home_used = hr["home_steps"]
                    row.update({k: hr[k] for k in ("home_steps", "home_from_cm", "home_from_deg", "home_err_cm",
                                                   "home_err_deg", "home_grip")})
                row["already_success"] = int(bool(env._check_success()))
                instr = tb["instr"][ep]
                h_left = max(H - t0 - home_used, 1)
                row["horizon_left"] = h_left
                if args.replay:
                    acts = tb["actions"][g0 + t0:g0 + n]
                    r = run_episode(env, task, seed, lambda o_, t: acts[t:t + 16], len(acts) + 50, reset_obs=obs)
                else:
                    runner.set_task(task, instr, env=env, cmd_opts={}, rng=np.random.default_rng(seed + 7))
                    r = run_episode(env, task, seed, lambda o_, t: runner.act(o_), h_left, reset_obs=obs)
                n_ok += r["success"]; n_run += 1
                row.update(task=task, episode=i, seed=seed, success=r["success"], seconds=r["seconds"], llm_calls=0,
                           input_tokens=0, output_tokens=0, cost_usd=0, code_commit=commit, checkpoint_step=step,
                           format=fmt, run_id=run_id, steps=r["steps"], instruction=instr)
                w.writerow(row)
                f.flush()
                print(json.dumps({k: row.get(k) for k in ("task", "condition", "episode", "demo_episode", "success",
                                                          "steps", "t0", "already_success", "state_err0",
                                                          "pert_achieved_cm", "pert_err_cm", "home_steps", "home_err_cm")}), flush=True)
            print(f"HANDOFF {task} {cond}: {n_ok}/{n_run}", flush=True)
        env.close()
    f.close()


if __name__ == "__main__":
    main()
