"""Primitives track scoring (D47; Adi Dec 1 items a and c). Simulator ground truth is used only to grade and to
play a perfect agent (the oracle sequencer and its targets); the policy sees its usual inputs.

  demo   (a) each primitive from held-out demo states: reset to demo `ep`, set the saved state at the segment's
         start, command = primitive name + the segment's labelled points, run for 2 x the segment's length
         (at least 40 steps), grade the primitive's own criterion.
  rand   (b) reach from random start poses: the demo start pose + a random --start-offset-cm offset, then reach
         (primitive checkpoint) or the whole-task command (--whole, control); success = gripper within 6 cm of the
         target within 1.5 x the reach p90; d0_cm column = start distance (cm), k = homing steps.
  seq    (c) whole task by sequencing primitives with an oracle: env.reset(seed), the task's primitive order
         (most common order in training labels), targets from the simulator, each primitive runs until its
         criterion holds or its budget (1.5 x the 90th-percentile training length) runs out; success = the
         task's own check at any step. RUA_SCENES=all_new for unseen kitchens.

Zero test (untrained checkpoint, local, Dec 1): reach and the moves score 0, but grasp and release pass from
demo states (the fingers already touch the target, so a constant close / open passes). Report grasp and release
against that floor; the informative (a) rows are reach and the moves.

Criteria (graded every step):
  reach    gripper within (demo pre-contact distance to the target + 2 cm) of the target   [demo mode]
           gripper within 6 cm of the target                                                 [seq mode]
  grasp    gripper command closed and gripper touching the target, 5 steps in a row
  carry    object within 8 cm of the goal point (while touching the gripper)
  pull/push/turn/lift   the task's success check
  release  gripper open and not touching the target
  retreat  gripper within 5 cm of the retreat point, or the task's success check

    python -m policy.prim_eval --ckpt CKPT --tasks OpenDrawer --mode demo --eps 450-499
    python -m policy.prim_eval --ckpt CKPT --tasks OpenDrawer --mode seq --episodes 50 --seed0 1000
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from policy import paths, sim
from policy.primitives import MOVE, _eps, _object_task, _target_bodies, load_segments, prim_text

MOVES = ("pull", "push", "turn", "lift")


class Grader:
    def __init__(self, env, task: str, success=None):
        # success: optional callable env -> bool for the task's end state (chains: the step's own check, since
        # env._check_success() is the base env's task there)
        self.env, self.task, self.success = env, task, success
        m = env.sim.model
        names = [m.body(i).name for i in range(m.nbody)]
        self.grip = {i for i, n in enumerate(names) if n.startswith("gripper0_") or n == "robot0_right_hand"}
        self.tgt, _ = _target_bodies(env, task)
        self.obj = None
        if _object_task(task):
            self.obj = next(i for i, n in enumerate(names) if n == "obj_main" or (n.startswith("obj_") and
                                                                                   m.body_parentid[i] == 0))

    def touching(self) -> bool:
        m, d = self.env.sim.model, self.env.sim.data
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 in self.grip and b2 in self.tgt) or (b2 in self.grip and b1 in self.tgt):
                return True
        return False

    def succeeded(self) -> bool:
        return bool(self.success(self.env)) if self.success is not None else bool(self.env._check_success())

    def obj_pos(self):
        return None if self.obj is None else np.array(self.env.sim.data.xpos[self.obj])

    def target_pos(self):
        if self.obj is not None:
            return self.obj_pos()
        from simlib.truth import target_part
        return np.asarray(target_part(self.env, self.task).pos, float)

    def done(self, name: str, obs: dict, grip_cmd: float, target, goal, reach_tol: float) -> bool:
        eef = np.asarray(obs["robot0_eef_pos"])
        if name == "reach":
            return target is not None and np.linalg.norm(eef - target) <= reach_tol
        if name == "grasp":
            return grip_cmd > 0 and self.touching()
        if name == "carry":
            p = self.obj_pos()
            return p is not None and goal is not None and np.linalg.norm(p - goal) <= 0.08 and self.touching()
        if name in MOVES:
            # RoboCasa's TurnOnMicrowave success also needs the gripper >15 cm from the button, which a push can
            # never meet (the release/retreat does): the push is done when the microwave is on
            if self.task == "TurnOnMicrowave" and self.success is None:
                return bool(self.env.microwave.get_state()["turned_on"])
            return self.succeeded()
        if name == "release":
            return grip_cmd < 0 and not self.touching()
        if name == "retreat":
            return self.succeeded() or (target is not None and np.linalg.norm(eef - target) <= 0.05)
        raise ValueError(name)


def run_primitive(env, runner, grader: Grader, name: str, target, goal, obs: dict, budget: int,
                  reach_tol: float = 0.06, execute: int = 8, success_any: list | None = None) -> tuple[dict, dict]:
    """Run one primitive until its criterion holds or `budget` steps pass. Returns (obs, result)."""
    runner.policy.set_instruction(prim_text(name))
    has = [target is not None, goal is not None]
    runner.cmd = {"grasp_world": None if target is None else np.asarray(target, float),
                  "place_world": None if goal is None else np.asarray(goal, float), "has": has}
    t, ok, task_ok, streak = 0, False, False, 0
    min_d = np.inf
    while t < budget and not ok:
        chunk = runner.act(obs)
        for a in sim.lerobot_to_env_action(np.asarray(chunk)[:execute]):
            obs, _, _, _ = env.step(a)
            t += 1
            if name == "reach" and target is not None:
                min_d = min(min_d, float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - target)))
            task_ok = task_ok or grader.succeeded()
            # grasp must hold for 5 consecutive steps (a demo-state start already has the fingers on the target)
            streak = streak + 1 if grader.done(name, obs, float(a[6]), target, goal, reach_tol) else 0
            if streak >= (5 if name == "grasp" else 1):
                ok = True
                break
            if t >= budget:
                break
    if success_any is not None:
        success_any.append(task_ok)
    # end-of-primitive distances (failure diagnosis, Adi Dec 2): gripper to target, object to goal
    eef = np.asarray(obs["robot0_eef_pos"])
    end_d = "" if target is None else round(float(np.linalg.norm(eef - np.asarray(target))) * 100, 1)
    obj = grader.obj_pos() if hasattr(grader, "obj_pos") else None
    goal_d = "" if (obj is None or goal is None) else round(float(np.linalg.norm(obj - np.asarray(goal))) * 100, 1)
    return obs, {"ok": int(ok), "steps": t, "min_dist_cm": round(min_d * 100, 2) if np.isfinite(min_d) else "",
                 "end_eef_target_cm": end_d, "end_obj_goal_cm": goal_d, "touching": int(grader.touching()),
                 "budget": budget}


# ---------------------------------------------------------------- (a) from demo states
def eval_demo(args, runner, task: str, w) -> None:
    from policy.label_commands import eef_world
    from policy.data import task_quantiles
    ds = paths.task_dir(task)
    labels = load_segments(task, Path(args.labels) if args.labels else None)
    env = sim.make_env(ds, cams=sorted(set(runner.cams) | {"left", "right"}), size=256, depth=True)
    runner.env = env
    runner.quant = task_quantiles(runner.stats, task)
    for ep in _eps(args.eps)[args.shard::args.nshards]:
        if ep not in labels:
            continue
        states, _, _ = sim.episode_extras(ds, ep)
        tb_states = _demo_states(ds, ep)
        for k, sg in enumerate(labels[ep]):
            sim.reset_to_episode(env, ds, ep)
            env.sim.set_state_from_flattened(states[sg["start"]])
            env.sim.forward()
            if hasattr(env, "update_state"):
                env.update_state()
            obs = env._get_observations(force_update=True)
            grader = Grader(env, task)
            tgt = None if sg.get("target_world") is None else np.asarray(sg["target_world"])
            goal = None if sg.get("goal_world") is None else np.asarray(sg["goal_world"])
            tol = 0.06
            if sg["name"] == "reach" and tgt is not None:
                tol = float(np.linalg.norm(eef_world(tb_states[sg["end"] - 1]) - tgt)) + 0.02
            n = sg["end"] - sg["start"]
            t0 = time.time()
            torch_seed(ep * 100 + k)
            obs, r = run_primitive(env, runner, grader, sg["name"], tgt, goal, obs, max(40, 2 * n), reach_tol=tol)
            w.writerow({"task": task, "mode": "demo", "episode": ep, "k": k, "primitive": sg["name"], "ok": r["ok"],
                        "steps": r["steps"], "demo_len": n, "min_dist_cm": r["min_dist_cm"],
                        "seconds": round(time.time() - t0, 1), "ckpt": args.ckpt, "code_commit": paths.code_commit()})


def _demo_states(ds: Path, ep: int) -> np.ndarray:
    import pandas as pd
    f = next(Path(ds).glob(f"data/*/episode_{ep:06d}.parquet"))
    return np.stack(pd.read_parquet(f, columns=["observation.state"])["observation.state"].to_list())


def torch_seed(s: int) -> None:
    import torch
    torch.manual_seed(int(s))


# ---------------------------------------------------------------- (c) oracle sequencer
def plan_stats(task: str, labels: dict) -> dict:
    """From training labels: the most common primitive order, 90th-percentile length per primitive, median move
    displacement in the fixture frame, median retreat displacement in the base frame (start -> end)."""
    from collections import Counter
    order = Counter(tuple(s["name"] for s in segs) for segs in labels.values()).most_common(1)[0][0]
    lens, disp = {}, {}
    for segs in labels.values():
        for s in segs:
            lens.setdefault(s["name"], []).append(s["end"] - s["start"])
            if s.get("disp_fixture") is not None and s["name"] in MOVES:
                disp.setdefault(s["name"], []).append(s["disp_fixture"])
    return {"order": list(order), "p90": {k: float(np.percentile(v, 90)) for k, v in lens.items()},
            "disp_fixture": {k: np.median(np.asarray(v), 0) for k, v in disp.items()}}


def oracle_points(env, task: str, grader: Grader, name: str, ps: dict, obs: dict):
    """Simulator targets for primitive `name` in the current state (the perfect agent)."""
    from policy.commands_gt import perfect_command
    eef = np.asarray(obs["robot0_eef_pos"])
    if name in ("reach", "grasp", "release"):
        return grader.target_pos(), None
    if name == "carry":
        place = perfect_command(env, task)["place_world"]
        return grader.obj_pos(), None if place is None else np.asarray(place, float)
    if name in MOVES:
        tp = grader.target_pos()
        dfix = ps["disp_fixture"].get(name)
        if dfix is None or not grader.tgt:
            return tp, None
        R = env.sim.data.xmat[min(grader.tgt)].reshape(3, 3)
        return tp, tp + R @ dfix
    if name == "retreat":
        return eef + np.array([0.0, 0.0, 0.10]), None          # lift straight up 10 cm
    raise ValueError(name)


def eval_seq(args, runner, task: str, w) -> None:
    from policy.data import task_quantiles
    ds = paths.task_dir(task)
    labels = load_segments(task, Path(args.labels) if args.labels else None)
    from policy.extract_frames import episode_lengths
    n_demo = len(episode_lengths(ds))
    ps = plan_stats(task, {e: s for e, s in labels.items() if e < n_demo - args.prim_holdout})   # training demos
    env = sim.make_env(ds, cams=sorted(set(runner.cams) | {"left", "right"}), size=256, depth=True)
    runner.env = env
    runner.quant = task_quantiles(runner.stats, task)
    H = paths.horizon(task)
    for i in range(args.shard, args.episodes, args.nshards):
        seed = args.seed0 + i
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        torch_seed(seed)
        grader = Grader(env, task)
        t0, steps, task_ok, trail = time.time(), 0, [], []
        for name in ps["order"]:
            tgt, goal = oracle_points(env, task, grader, name, ps, obs)
            budget = int(min(1.5 * ps["p90"][name], H - steps))
            if budget <= 0:
                break
            obs, r = run_primitive(env, runner, grader, name, tgt, goal, obs, budget, success_any=task_ok)
            steps += r["steps"]
            trail.append(f"{name}:{r['ok']}:{r['steps']}")
            if any(task_ok):
                break
        w.writerow({"task": task, "mode": "seq", "episode": seed, "k": len(trail), "primitive": " ".join(trail),
                    "ok": int(any(task_ok)), "steps": steps, "demo_len": "", "min_dist_cm": "",
                    "seconds": round(time.time() - t0, 1), "ckpt": args.ckpt, "code_commit": paths.code_commit()})


# ---------------------------------------------------------------- (b) reach from random start poses
def eval_rand(args, runner, task: str, w) -> None:
    """env.reset(seed), drive the gripper to the task's demo start pose plus a random offset of --start-offset-cm
    (uniform direction in the base frame, policy/homing.py), then reach for the target. Primitive checkpoints get
    "primitive: reach" + the simulator target; a whole-task checkpoint (--whole) gets its perfect task command.
    Success: the gripper within 6 cm of the target within the budget (1.5 x the reach p90 of the training labels)."""
    from policy import homing
    from policy.data import task_quantiles
    from policy.extract_frames import episode_lengths
    ds = paths.task_dir(task)
    labels = load_segments(task, Path(args.labels) if args.labels else None)
    n_demo = len(episode_lengths(ds))
    ps = plan_stats(task, {e: s for e, s in labels.items() if e < n_demo - args.prim_holdout})
    env = sim.make_env(ds, cams=sorted(set(runner.cams) | {"left", "right"}), size=256, depth=True)
    runner.env = env
    budget = int(1.5 * ps["p90"]["reach"])
    for i in range(args.shard, args.episodes, args.nshards):
        seed = args.seed0 + i
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        torch_seed(seed)
        rng = np.random.default_rng(seed + 17)
        home = homing.home_pose(task)
        v = rng.normal(size=3)
        pose = dict(home, pos=(np.asarray(home["pos"]) + args.start_offset_cm / 100 * v / np.linalg.norm(v)).tolist())
        box = {"obs": obs}

        def step(a12):
            box["obs"], _, _, _ = env.step(sim.lerobot_to_env_action(np.asarray(a12)[None])[0])
            return True
        hres = homing.drive_home(step, lambda: sim.state16(box["obs"]), pose, max_steps=150)
        obs = box["obs"]
        grader = Grader(env, task)
        tgt = grader.target_pos()
        d0 = float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - tgt))
        t0 = time.time()
        stop = -1.0 if args.full_budget else 0.06   # --full-budget: never stop early, so min_dist is not censored
        if args.whole:
            runner.set_task(task, env.get_ep_meta().get("lang", ""), env=env, rng=np.random.default_rng(seed + 7))
            min_d, t = d0, 0
            while t < budget and min_d > stop:
                for a in sim.lerobot_to_env_action(np.asarray(runner.act(obs))[:8]):
                    obs, _, _, _ = env.step(a)
                    t += 1
                    min_d = min(min_d, float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - tgt)))
                    if min_d <= stop or t >= budget:
                        break
            r = {"ok": int(min_d <= 0.06), "steps": t, "min_dist_cm": round(min_d * 100, 2)}
        else:
            runner.quant = task_quantiles(runner.stats, task)
            obs, r = run_primitive(env, runner, grader, "reach", tgt, None, obs, budget, reach_tol=0.06 if stop > 0 else -1.0)
            if stop < 0:
                r["ok"] = int(r["min_dist_cm"] != "" and r["min_dist_cm"] <= 6.0)
        label = "reach"
        if args.next:
            label, r = _rand_next(env, runner, grader, task, ps, obs, r, budget, args.whole)
        w.writerow({"task": task, "mode": f"rand{args.start_offset_cm:g}" + ("_next" if args.next else "")
                    + ("_whole" if args.whole else ""),
                    "episode": seed, "k": hres.get("home_steps", ""), "primitive": label, "ok": r["ok"],
                    "steps": r["steps"], "demo_len": "", "d0_cm": round(d0 * 100, 1), "min_dist_cm": r["min_dist_cm"],
                    "seconds": round(time.time() - t0, 1), "ckpt": args.ckpt, "code_commit": paths.code_commit()})


def _rand_next(env, runner, grader, task, ps, obs, r, budget, whole):
    """D58: after the reach, the next segment of the task's usual order (grasp for pick-place and drawer, push for
    microwave), with simulator targets, scored by that segment's own done rule. Primitive arm: `reach` ran (up to
    `budget`), then the next primitive gets 1.5 x its p90. Whole-task arm: the reach loop already ran; the policy
    keeps going for the same extra budget, checked every step by the same rule. ok = the next segment's rule held."""
    nxt = ps["order"][1]
    tgt, goal = oracle_points(env, task, grader, nxt, ps, obs)
    b2 = int(1.5 * ps["p90"][nxt])
    if not whole:
        obs, r2 = run_primitive(env, runner, grader, nxt, tgt, goal, obs, b2)
    else:
        t, ok, streak = 0, False, 0
        while t < b2 and not ok:
            for a in sim.lerobot_to_env_action(np.asarray(runner.act(obs))[:8]):
                obs, _, _, _ = env.step(a)
                t += 1
                streak = streak + 1 if grader.done(nxt, obs, float(a[6]), tgt, goal, 0.06) else 0
                if streak >= (5 if nxt == "grasp" else 1):
                    ok = True
                    break
                if t >= b2:
                    break
        r2 = {"ok": int(ok), "steps": t}
    label = f"reach:{r['ok']}:{r['steps']} {nxt}:{r2['ok']}:{r2['steps']}"
    return label, {**r, "ok": r2["ok"], "steps": r["steps"] + r2["steps"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--mode", choices=("demo", "seq", "rand"), required=True)
    ap.add_argument("--start-offset-cm", type=float, default=15.0, help="rand: start pose offset from the demo start")
    ap.add_argument("--whole", action="store_true", help="rand: the checkpoint is a whole-task policy (control)")
    ap.add_argument("--labels", default=None, help="primitive label dir (default $SCR/primitives/labels)")
    ap.add_argument("--eps", default="450-499", help="demo mode: held-out demos")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--next", action="store_true", help="rand: after the reach, score the next segment (D58)")
    ap.add_argument("--full-budget", action="store_true", help="rand: run the whole budget (uncensored min distance)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--prim-holdout", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from policy.eval import PolicyRunner
    import torch
    runner = PolicyRunner(args.ckpt, device="cuda" if torch.cuda.is_available() else "cpu")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "mode", "episode", "k", "primitive", "ok", "steps", "demo_len",
                                          "d0_cm", "min_dist_cm", "seconds", "ckpt", "code_commit"])
        w.writeheader()
        for task in args.tasks:
            {"demo": eval_demo, "seq": eval_seq, "rand": eval_rand}[args.mode](args, runner, task, w)
            f.flush()


if __name__ == "__main__":
    main()
