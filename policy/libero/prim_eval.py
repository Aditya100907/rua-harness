"""Score LIBERO primitives (research file 169, gates 1 and 2): arm P run as a scripted primitive sequence.

Modes
  seq    one libero_90 task from its benchmark init states: the task's most common primitive sequence (from the
         training labels), oracle targets from the simulator, oracle termination rules. Gate 2 compares this with
         arm A (policy.libero.eval, the whole-task 3D command) on the same init states.
  Before carry or pull the sequence checks the gripper touches the target; if not it stops with failed_at
  "<primitive>_not_held" (a failed grasp, not a failed move).
  demo   gate 1: each primitive started from a held-out demo's own state at the segment start (labels' last
         demos, left out of training with --libero-holdout), oracle target, oracle termination; success = the
         termination rule fires within the budget.

Oracle termination (debug, labelled oracle in the CSV; RoboCasa prim_eval's Grader rules):
  reach    gripper touches the target, or the grip site is within 6 cm of the target point
  grasp    close commanded and the gripper touching the target for 5 steps in a row
           (--grasp-rule hold15: 15 steps; lift3: 5 steps, then the next carry must lift the object 3 cm in contact
            within 20 steps, else the sequence goes back to reach + grasp once; prim_seq then lists carry_lost)
  carry    the object is within 8 cm of the place point (BDDL region site) while touching, or the task succeeds
  turn / push / pull   the task's success check
  release  gripper open and not touching the target
  retreat  grip site within 5 cm of its target (10 cm above where it started)
  pick     (pick / place cut, Xiatao Dec 18) gripper touching the target and the target 3 cm above its height at
           the pick start
  place    the task's success check
Budget per primitive: 1.5 x the p90 length of that primitive in the training labels (multiple of 8).

    python -m policy.libero.prim_eval --ckpt CK --prims-dir DIR --task libero_90/KITCHEN_SCENE3_turn_on_the_stove \
        --mode seq --episodes 50
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from policy import paths
from policy.libero import prims as P
from policy.libero import sim
from policy.libero.eval import COLS, LiberoPolicyRunner

MOVES = ("carry", "turn", "push", "pull", "place")


def plan_stats(labels: dict, holdout: int) -> tuple[list[str], dict, dict]:
    """(most common primitive sequence, budget per primitive, median world displacement per move)."""
    eps = {e: v for e, v in labels["episodes"].items() if e < 50 - holdout}
    seqs = collections.Counter(tuple(s["name"] for s in v["segments"]) for v in eps.values())
    lens, disp = collections.defaultdict(list), collections.defaultdict(list)
    for v in eps.values():
        for s in v["segments"]:
            lens[s["name"]].append(s["end"] - s["start"])
            if s["name"] in MOVES and s.get("goal") and s.get("target"):
                disp[s["name"]].append(np.subtract(s["goal"], s["target"]))
    budget = {k: int(np.ceil(1.5 * np.percentile(v, 90) / 8) * 8) for k, v in lens.items()}
    return list(seqs.most_common(1)[0][0]), budget, {k: np.median(v, 0) for k, v in disp.items()}


class Grader:
    """Simulator state for the oracle rules (grading only; the policy never sees it)."""

    def __init__(self, env):
        self.env, e = env, env.env
        self.spec = P.goal_spec(env)
        self.tgt, self.main = P.target_bodies(env, self.spec)
        m = e.sim.model
        names = [m.body(i).name for i in range(m.nbody)]
        self.grip = {i for i, n in enumerate(names) if n.startswith("gripper0_") or n == "robot0_right_hand"}
        self.site = m.site_name2id("gripper0_grip_site")
        self.run = 0

    def base(self):
        return P.base_pose(self.env)

    def eef(self) -> np.ndarray:
        return P.to_base(self.env.env.sim.data.site_xpos[self.site], self.base())

    def target(self) -> np.ndarray:
        return P.to_base(self.env.env.sim.data.body_xpos[self.main], self.base())

    def place(self):
        p = P.place_point(self.env, self.spec)
        return None if p is None else P.to_base(p, self.base())

    def touching(self) -> bool:
        e = self.env.env
        m, d = e.sim.model, e.sim.data
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 in self.grip and b2 in self.tgt) or (b2 in self.grip and b1 in self.tgt):
                return True
        return False

    def done(self, name: str, obs, cmd: dict) -> bool:
        if name == "reach":
            return self.touching() or np.linalg.norm(self.eef() - np.asarray(cmd["target"])) < 0.06
        if name == "grasp":
            ok = self.touching() and self._last_close      # close commanded and the fingers on the target
            self.run = self.run + 1 if ok else 0
            return self.run >= self.grasp_need
        if name == "carry":
            g = cmd.get("goal")
            if self.carry_rule is not None:     # research D69: demo-derived, frozen in carry_thresholds.json
                th = self.carry_rule
                pl = P.place_point(self.env, self.spec)
                if pl is None:
                    return bool(self.env.check_success())
                d = self.env.env.sim.data.body_xpos[self.main] - np.asarray(pl)
                return self.env.check_success() or (self.touching() and np.linalg.norm(d[:2]) <= th["xy_max"]
                                                     and th["dz_min"] <= d[2] <= th["dz_max"])
            return self.env.check_success() or (g is not None and self.touching() and
                                                 np.linalg.norm(self.target() - np.asarray(g)) < 0.08)
        if name in ("turn", "push", "pull", "place"):
            return bool(self.env.check_success())
        if name == "pick":
            return self.touching() and self.obj_z() - self.pick_z0 >= LIFT_M
        if name == "release":
            return not self.touching() and not self._last_close
        if name == "retreat":
            return np.linalg.norm(self.eef() - np.asarray(cmd["target"])) < 0.05
        return False

    _last_close = False
    carry_rule = None       # per-task thresholds dict when --carry-rule demo
    grasp_need = 5          # closed + touching steps for grasp done (--grasp-rule hold15: 15)
    probe = None            # --grasp-rule lift3: (object z at carry start, steps) until the lift is confirmed
    pick_z0 = 0.0           # pick: object z when the pick started
    lift_ok = None          # lift3 result of the last carry: True lifted, False lost or no lift, None not probed

    def obj_z(self) -> float:
        return float(self.env.env.sim.data.body_xpos[self.main][2])

    def contact_detail(self) -> list[dict]:
        """Gripper-target contacts (--trace, seam diagnosis): gripper body, contact point relative to the target body
        origin in the world frame (cm), normal force (N). Grading and diagnosis only."""
        import mujoco
        e = self.env.env
        m, d = e.sim.model, e.sim.data
        mm, dd = getattr(m, "_model", m), getattr(d, "_data", d)
        o = d.body_xpos[self.main]
        out, f6 = [], np.zeros(6)
        for j, c in enumerate(d.contact[:d.ncon]):
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            gb = b1 if b1 in self.grip and b2 in self.tgt else b2 if b2 in self.grip and b1 in self.tgt else None
            if gb is None:
                continue
            mujoco.mj_contactForce(mm, dd, j, f6)
            out.append(dict(body=m.body(gb).name.replace("gripper0_", ""),
                            rel=np.round(100 * (np.asarray(c.pos) - o), 1).tolist(), fn=round(float(abs(f6[0])), 2)))
        return out


def oracle_cmd(name: str, g: Grader, disp: dict) -> dict:
    t = g.target()
    if name in ("reach", "grasp", "release", "pick"):
        return {"target": t.tolist(), "goal": None}
    if name == "retreat":
        return {"target": (g.eef() + np.array([0, 0, 0.10])).tolist(), "goal": None}
    if name in ("carry", "place") and g.place() is not None:
        return {"target": t.tolist(), "goal": g.place().tolist()}
    d = disp.get(name, np.zeros(3))
    return {"target": t.tolist(), "goal": (t + d).tolist()}


LIFT_M, LIFT_STEPS = 0.03, 20     # --grasp-rule lift3 (Adi, Dec 3: grasp-to-carry seam test)


def bridge_chunk(chunk: np.ndarray, bridge: dict | None, execute: int, blend: int) -> np.ndarray:
    """Receding horizon with bridging (Adi, Dec 4). Without blend: the first `execute` steps. With blend: the next
    chunk is queried `blend` steps before the executed horizon ends, so a chunk runs for execute - blend steps, and
    step k < blend is a linear cross-fade (weight (k+1)/(blend+1) on the new chunk) from the previous chunk's
    step since+k to the new chunk's step k, where `since` counts the steps run since the previous chunk was
    queried. The bridge state persists across primitives, so a primitive that ends mid-chunk (grasp done) hands its
    unexecuted plan into the next primitive's first chunk: the grasp-to-carry seam."""
    chunk = np.asarray(chunk, np.float64)
    if blend <= 0 or bridge is None:
        return chunk[:execute]
    run = chunk[:execute - blend].copy()
    prev, since = bridge.get("prev"), bridge.get("since", 0)
    if prev is not None:
        for k in range(min(blend, len(run))):
            if since + k < len(prev):
                w = (k + 1) / (blend + 1)
                run[k] = (1 - w) * prev[since + k] + w * chunk[k]
    bridge["prev"], bridge["since"] = chunk, 0
    return run


TRACE_CARRY = 20     # --trace: carry steps logged after a grasp (drops happen in the first ~4-8)


def trace_step(g: Grader, name: str, used: int, a: np.ndarray, obs: dict) -> dict:
    """One --trace line: gripper command and opening, object height, eef-to-object offset, contacts."""
    q = obs.get("robot0_gripper_qpos")
    return dict(prim=name, k=used, close=int(a[6] > 0), width=None if q is None else round(float(abs(q[0]) + abs(q[1])) * 100, 2),
                obj_z=round(100 * g.obj_z(), 1),
                eef_obj=np.round(100 * (g.eef() - g.target()), 1).tolist(), contacts=g.contact_detail())


def run_primitive(env, runner, g: Grader, name: str, cmd: dict, obs, budget: int, execute: int = 8,
                  t_left: int = 10 ** 9, blend: int = 0, bridge: dict | None = None,
                  trace: list | None = None, alog: list | None = None, lg: dict | None = None,
                  stop_on_lift: bool = False) -> tuple[bool, int, dict]:
    """alog / lg (--log-actions, bridging check): one record per executed step; lg carries the previous chunk and the
    steps run since it was queried across primitives, so a hand-off's raw jump compares against the old plan."""
    runner.set_points(P.prim_text(name), cmd["target"], cmd["goal"])
    g.run, used = 0, 0
    first = True
    handoff = alog is not None and lg.get("n", 0) > 0
    if alog is not None:
        lg["n"] = lg.get("n", 0) + 1
    while used < min(budget, t_left):
        chunk = runner.act(obs)
        raw_prev = None
        if alog is not None:
            pv, sn = lg.get("prev"), lg.get("since", 0)
            raw_prev = None if pv is None or sn >= len(pv) else np.asarray(pv[sn], float)
            lg["prev"], lg["since"] = np.asarray(chunk, float), 0
        for j, a in enumerate(bridge_chunk(chunk, bridge, execute, blend)):
            if bridge is not None:
                bridge["since"] = bridge.get("since", 0) + 1
            a = a.copy()
            if alog is not None:
                rec = dict(prim=name, k=used, chunk_start=int(j == 0), handoff=int(j == 0 and first and handoff),
                           a=np.round(a, 5).tolist())
                if j == 0:
                    rec["raw_new"] = np.round(np.asarray(chunk[0], float), 5).tolist()
                    rec["raw_prev"] = None if raw_prev is None else np.round(raw_prev, 5).tolist()
                alog.append(rec)
                lg["since"] += 1
            a[6] = 1.0 if a[6] > 0 else -1.0
            g._last_close = a[6] > 0
            if alog is not None:
                alog[-1]["a_exec"] = np.round(np.clip(a, -1, 1), 5).tolist()
            obs, _, _, _ = env.step(np.clip(a, -1, 1))
            used += 1
            if trace is not None and (name == "grasp" or (name == "carry" and used <= TRACE_CARRY)):
                trace.append(trace_step(g, name, used, a, obs))
            if g.probe is not None:     # lift3: the grasp holds only if the object rises 3 cm, in contact, within 20 steps
                if g.touching() and g.obj_z() - g.probe >= LIFT_M:
                    g.probe, g.lift_ok = None, True
                elif not g.touching() or used >= LIFT_STEPS:
                    g.probe, g.lift_ok = None, False
                    return False, used, obs
            if stop_on_lift and g.lift_ok:  # pa3 (D80 rerun): P's grasp ends at the confirmed 3 cm lift
                return True, used, obs
            if g.done(name, obs, cmd):
                return True, used, obs
            if used >= min(budget, t_left):
                break
        first = False
    return False, used, obs


def run_whole(env, runner, g: Grader, obs, t_left: int, stop_on_lift: bool, execute: int = 8):
    """Arm A (whole-task policy) on the live scene. D80 hand-off test. Stops at success, at t_left, or (stop_on_lift)
    at the lift3 condition: gripper closed and touching the target, and the target 3 cm above its height at the
    first closed contact, with contact unbroken since. Returns (status, steps, obs, lifted)."""
    runner.env, runner.cmd = env, None
    used, z0, lifted = 0, None, False
    while used < t_left:
        chunk = runner.act(obs)
        if chunk is None or len(chunk) == 0:
            break
        for a in np.asarray(chunk, np.float64)[:execute]:
            a = a.copy()
            a[6] = 1.0 if a[6] > 0 else -1.0
            g._last_close = a[6] > 0
            obs, _, _, _ = env.step(np.clip(a, -1, 1))
            used += 1
            if env.check_success():
                return "success", used, obs, lifted
            if g._last_close and g.touching():
                z0 = g.obj_z() if z0 is None else z0
                if g.obj_z() - z0 >= LIFT_M:
                    lifted = True
                    if stop_on_lift:
                        return "lifted", used, obs, lifted
            else:
                z0 = None
            if used >= t_left:
                break
    return "timeout", used, obs, lifted


def run_handoff(env, runner_p, runner_a, g: Grader, obs, seq: list, budget: dict, disp: dict, H: int,
                direction: str, execute: int = 8) -> dict:
    """D80 (Adi, Dec 8): ap = arm A until the lift3 condition, then arm P's plan from its first carry;
    pa = arm P's plan through its first grasp (touch5), then arm A to the end. Per-step log: phase, object z,
    touching, gripper command (grading only)."""
    log, phase = [], {"p": ""}
    step0 = env.step

    def _step(act, _s=step0):
        out = _s(act)
        log.append((phase["p"], g.obj_z(), int(g.touching()), float(np.asarray(act)[6])))
        return out
    env.step = _step
    t, ran, failed, lifted_a = 0, [], "", None
    try:
        if direction == "ap":
            phase["p"] = "A"
            st, used, obs, lifted_a = run_whole(env, runner_a, g, obs, H, stop_on_lift=True, execute=execute)
            t += used
            ran.append(f"A:{st}")
            if st == "lifted":
                k = seq.index("carry")
                for nm in seq[k:]:
                    if nm in ("carry", "pull") and not g.touching():
                        failed = f"{nm}_not_held"
                        break
                    phase["p"] = f"P:{nm}"
                    ok, used, obs = run_primitive(env, runner_p, g, nm, oracle_cmd(nm, g, disp), obs,
                                                  budget.get(nm, 64), execute=execute, t_left=H - t)
                    t += used
                    ran.append(f"P:{nm}:{int(ok)}")
                    if env.check_success():
                        break
                    if not ok:
                        failed = f"P:{nm}"
                        break
            elif st != "success":
                failed = "A:no_lift"
        else:
            k = seq.index("grasp")
            for nm in seq[:k + 1]:
                phase["p"] = f"P:{nm}"
                ok, used, obs = run_primitive(env, runner_p, g, nm, oracle_cmd(nm, g, disp), obs,
                                              budget.get(nm, 64), execute=execute, t_left=H - t)
                t += used
                ran.append(f"P:{nm}:{int(ok)}")
                if not ok:
                    failed = f"P:{nm}"
                    break
            if direction == "pa3" and not failed and not env.check_success():
                # Adi, Dec 9: P's grasp ends on a real lift: P's carry runs until the object is 3 cm up in contact
                # (lift3, within 20 steps), then the hand-off to A
                phase["p"] = "P:carry_to_lift3"
                g.probe, g.lift_ok = g.obj_z(), None
                ok, used, obs = run_primitive(env, runner_p, g, "carry", oracle_cmd("carry", g, disp), obs,
                                              budget.get("carry", 64), execute=execute, t_left=H - t,
                                              stop_on_lift=True)
                t += used
                ran.append(f"P:carry_to_lift3:{int(bool(g.lift_ok))}")
                g.probe = None
                if not g.lift_ok and not env.check_success():
                    failed = "P:no_lift3"
            if not failed and not env.check_success():
                phase["p"] = "A"
                st, used, obs, lifted_a = run_whole(env, runner_a, g, obs, H - t, stop_on_lift=False,
                                                    execute=execute)
                t += used
                ran.append(f"A:{st}")
                if st != "success":
                    failed = "A:timeout"
    finally:
        env.step = step0
    return {"success": int(env.check_success()), "steps": t, "ran": " ".join(ran), "failed": failed,
            "lifted_a": lifted_a, "log": log}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prims-dir", required=True)
    ap.add_argument("--task", required=True, help="<suite>/<task_name>")
    ap.add_argument("--mode", default="seq", choices=("seq", "demo"))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--holdout", type=int, default=5)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--carry-rule", default="dist8", choices=("dist8", "demo"),
                    help="carry done rule: dist8 = object within 8 cm of the place point while touching; demo = "
                         "frozen demo-derived xy/dz window (policy/libero/carry_thresholds.json, research D69)")
    ap.add_argument("--grasp-rule", default="touch5", choices=("touch5", "hold15", "lift3"),
                    help="grasp done rule (seam test, Adi Dec 3): touch5 = close + touching 5 steps (default); hold15 = "
                         "15 steps; lift3 = touch5, then the carry must lift the object 3 cm in contact within 20 steps, "
                         "else one retry of reach + grasp")
    ap.add_argument("--video", type=int, default=0, help="seq mode: save the first N episodes as mp4 (failure notes)")
    ap.add_argument("--trace", type=int, default=0, help="seq mode: for the first N episodes write a JSONL per-step "
                    "trace of grasp and the first 20 carry steps (gripper width, object z, contacts with force)")
    ap.add_argument("--blend", type=int, default=0, help="seq mode: receding horizon with bridging (0 = off; Adi Dec 4: "
                    "4 = query every 4 steps, cross-fade 4 steps, bridged across primitive hand-offs)")
    ap.add_argument("--execute", type=int, default=8, help="seq mode: chunk steps executed per query (with --blend, "
                    "execute - blend run; --execute 4 --blend 0 matches blend 4's replanning rate without the fade)")
    ap.add_argument("--log-actions", type=int, default=0, help="seq mode: for the first N episodes write a JSONL per "
                    "executed step (prim, chunk_start, handoff, action before and after gripper binarisation, raw jump "
                    "inputs raw_new / raw_prev at each new chunk): bridging check")
    ap.add_argument("--handoff", default="", choices=("", "ap", "pa", "pa3"),
                    help="D80: ap = arm A (--ckpt-a) until grasp + 3 cm lift, then arm P (--ckpt) from carry; pa = "
                         "arm P through grasp, then arm A; pa3 = as pa, but P's grasp ends at the lift3 condition (P's carry until "
                         "3 cm up in contact). Per-step object z / contact / gripper saved per episode")
    ap.add_argument("--state-log", action="store_true", help="D82: per-step simulator state and a stage label")
    ap.add_argument("--ckpt-a", default=None, help="--handoff: the whole-task (arm A) checkpoint")
    ap.add_argument("--inits", type=int, nargs="+", default=None, help="seq mode: run these init states only")
    ap.add_argument("--reuse-env", action="store_true",
                    help="keep one env across episodes (pre Dec 18 behaviour); default: a fresh env per episode "
                         "(Adi, Dec 18: all new LIBERO runs)")
    a = ap.parse_args()
    import torch
    suite, name = a.task.split("/")
    from libero.libero import get_libero_path
    bddl = os.path.join(get_libero_path("bddl_files"), suite, name + ".bddl")
    labels = P.load_labels(a.prims_dir, a.task)
    seq, budget, disp = plan_stats(labels, a.holdout)
    runner = LiberoPolicyRunner(a.ckpt, device=a.device)
    runner.set_task(a.task, P.prim_text(seq[0]))
    ck = Path(a.ckpt)
    step = int(ck.stem.split("_")[-1]) if ck.stem.startswith("ckpt_") else ""
    note = a.note or f"{ck.parent.name}_{step}_{a.mode}"
    out = Path(a.out) if a.out else paths.REPO / "results" / f"libero_prim_{note}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS + ["suite", "mode", "termination", "prim_seq", "prim_ok", "prim_steps", "prim_end",
                                             "failed_at", "primitive"] + (["blend"] if a.blend > 0 else [])
                       + (["handoff", "lifted_a"] if a.handoff else []) + ["fresh_env", "objective", "z0"]
                       + (__import__("policy.state_log", fromlist=["x"]).LABEL_COLS if a.state_log else []),
                       extrasaction="ignore")
    if new:
        w.writeheader()
    env = sim.make_env(bddl, size=sim.RAW_SIZE)
    H = sim.MAX_STEPS.get(suite, 400)
    commit = paths.code_commit()
    info_states = None
    if a.mode == "seq":
        from libero.libero import benchmark
        bm = benchmark.get_benchmark_dict()[suite]()
        tid = [bm.get_task(i).name for i in range(bm.n_tasks)].index(name)
        info_states = sim.init_states(bm.get_task(tid))
    print("plan", seq, "budget", budget, flush=True)
    runner_a = None
    if a.handoff:
        assert a.mode == "seq" and a.ckpt_a, "--handoff needs --mode seq and --ckpt-a"
        runner_a = LiberoPolicyRunner(a.ckpt_a, device=a.device)
        runner_a.set_task(a.task, P.prim_text(seq[0]))      # its command text comes from task_command() per episode
    eps_run = a.inits if a.inits is not None else list(range(a.episodes))
    first = True
    for i in eps_run[a.shard::a.nshards]:
        if not a.reuse_env and not first:       # fresh env per episode: nothing carries over from the last one
            env.close()
            env = sim.make_env(bddl, size=sim.RAW_SIZE)
        first = False
        torch.manual_seed(i)
        t0 = time.time()
        frames = [] if (a.mode == "seq" and i < a.video) else None
        if frames is not None:
            step0 = env.step

            def _step(act, _s=step0):
                out = _s(act)
                frames.append(np.concatenate(list(sim.images(out[0], size=None)), axis=1))
                return out
            env.step = _step
        if a.mode == "seq":
            obs = sim.reset_to_state(env, info_states[i % len(info_states)])
            for _ in range(sim.WAIT_STEPS):
                obs, _, _, _ = env.step(sim.NOOP)
            runner.env, runner.cmd = env, None
            g = Grader(env)
            if a.carry_rule == "demo":
                from policy.libero.carry_thresholds import load as _ct
                g.carry_rule = _ct().get(a.task)
            g.grasp_need = 15 if a.grasp_rule == "hold15" else 5
            slog, _st_slog = None, None
            if a.state_log:         # D82: per-step simulator state over the whole episode (grading only)
                from policy.state_log import LiberoStateLog
                slog, _st_slog = LiberoStateLog(env), env.step

                def _sl_step(act, _s=_st_slog):
                    o = _s(act)
                    slog.step(float(np.asarray(act)[6]))
                    return o
                env.step = _sl_step
            oks, steps, failed, t, ends, ran, retries, k = [], [], "", 0, [], [], 0, 0
            bridge = {} if a.blend > 0 else None
            trace = [] if i < a.trace else None
            alog, lg = ([], {}) if i < a.log_actions else (None, None)
            if a.handoff:
                hr = run_handoff(env, runner, runner_a, g, obs, seq, budget, disp, H, a.handoff, execute=a.execute)
                td = out.with_suffix("")
                td.mkdir(parents=True, exist_ok=True)
                lgx = hr.pop("log")
                np.savez(td / f"{name}_ep{i:03d}_handoff.npz", phase=np.array([x[0] for x in lgx]),
                         obj_z=np.array([x[1] for x in lgx]), touch=np.array([x[2] for x in lgx]),
                         grip=np.array([x[3] for x in lgx]))
                rows = [dict(task=a.task, episode=i, seed=i, success=hr["success"], steps=hr["steps"],
                             prim_seq=hr["ran"], failed_at=hr["failed"], handoff=a.handoff, lifted_a=hr["lifted_a"])]
                k = len(seq)        # skip the plain sequence below
            while k < len(seq):
                nm = seq[k]
                k += 1
                # held check (research D64 amendment): a carry or pull (push and turn need no hold) that starts with nothing in the
                # gripper is not a test of that primitive; stop and record why instead of running it empty
                if nm in ("carry", "pull", "place") and not g.touching():
                    failed = f"{nm}_not_held"
                    break
                cmd = oracle_cmd(nm, g, disp)
                if nm == "pick":
                    g.pick_z0 = g.obj_z()
                if a.grasp_rule == "lift3" and nm == "carry" and k >= 2 and seq[k - 2] == "grasp":
                    g.probe, g.lift_ok = g.obj_z(), None
                nb = budget.get(nm, 64)
                if nm == "grasp" and a.grasp_rule == "hold15":
                    nb += g.grasp_need  # the demo grasp budget (~16 steps) leaves no room for a 15-step hold
                ok, used, obs = run_primitive(env, runner, g, nm, cmd, obs, nb, execute=a.execute, t_left=H - t,
                                              blend=a.blend, bridge=bridge, trace=trace, alog=alog, lg=lg)
                g.probe = None
                t += used
                ran.append(nm if g.lift_ok is not False or nm != "carry" else "carry_lost")
                oks.append(int(ok)); steps.append(used)
                # end state per primitive (failure notes): gripper-to-target and object-to-goal (cm), touching
                gd = "" if cmd.get("goal") is None else round(100 * float(np.linalg.norm(g.target() - np.asarray(cmd["goal"]))), 1)
                ends.append(f"{nm}:eef{round(100 * float(np.linalg.norm(g.eef() - np.asarray(cmd['target']))), 1)}"
                            f":goal{gd}:touch{int(g.touching())}")
                if env.check_success():
                    break
                if ran[-1] == "carry_lost" and retries < 1 and "reach" in seq[:k]:
                    retries += 1                    # lift3: object left behind, go back to reach + grasp once
                    k = max(i for i in range(k - 1) if seq[i] == "reach")
                    g.lift_ok = None
                    continue
                if not ok:
                    failed = nm
                    break
            succ = int(env.check_success())
            if not a.handoff:
                rows = [dict(task=a.task, episode=i, seed=i, success=succ, steps=t, prim_seq=" ".join(ran),
                             prim_ok=",".join(map(str, oks)), prim_steps=",".join(map(str, steps)), failed_at=failed,
                             prim_end=" ".join(ends), **({"blend": a.blend} if a.blend > 0 else {}))]
            if slog is not None:
                env.step = _st_slog
                rows[0].update(slog.label(H, int(rows[0]["steps"]), bool(rows[0]["success"])))
                td = out.with_suffix("")
                td.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(td / f"{name}_ep{i:03d}_state.npz", **slog.arrays())
            if alog:
                td = out.with_suffix("")
                td.mkdir(parents=True, exist_ok=True)
                with open(td / f"{name}_ep{i:03d}_actions.jsonl", "w") as tf:
                    for ln in alog:
                        tf.write(json.dumps(dict(ln, episode=i, success=succ, blend=a.blend, execute=a.execute)) + "\n")
            if trace:
                td = out.with_suffix("")
                td.mkdir(parents=True, exist_ok=True)
                with open(td / f"{name}_ep{i:03d}_trace.jsonl", "w") as tf:
                    for ln in trace:
                        tf.write(json.dumps(ln) + "\n")
        else:       # gate 1: each primitive of held-out demo i (labels' last demos), from its start state
            import h5py
            eps = sorted(e for e in labels["episodes"] if e >= 50 - a.holdout)
            if i >= len(eps):
                break
            ep = eps[i]
            from policy.libero.data import demo_path
            rows = []
            with h5py.File(demo_path(a.task), "r") as h:
                d = h["data"][sim.demo_keys(h)[ep]]
                for sg in labels["episodes"][ep]["segments"]:
                    sim.reset_to_demo(env, d)
                    env.env.sim.set_state_from_flattened(d["states"][sg["start"]])
                    env.env.sim.forward()
                    obs = env.env._get_observations(force_update=True)
                    runner.env, runner.cmd = env, None
                    g = Grader(env)
                    if a.carry_rule == "demo":
                        from policy.libero.carry_thresholds import load as _ct
                        g.carry_rule = _ct().get(a.task)
                    g._last_close = sg["name"] in ("carry", "release") or (
                        sg["name"] in MOVES and d["actions"][sg["start"]][6] > 0)
                    cmd = oracle_cmd(sg["name"], g, disp)
                    ok, used, obs = run_primitive(env, runner, g, sg["name"], cmd, obs, budget.get(sg["name"], 64))
                    rows.append(dict(task=a.task, episode=ep, seed=ep, success=int(ok), steps=used,
                                     primitive=sg["name"]))
        if frames is not None:
            env.step = step0
            if frames:
                import imageio
                vd = out.with_suffix("")
                vd.mkdir(parents=True, exist_ok=True)
                tag = "ok" if rows[0]["success"] else f"fail_{rows[0].get('failed_at') or 'timeout'}"
                imageio.mimsave(vd / f"{name}_ep{i:03d}_{tag}.mp4", frames[::2], fps=10)
        for row in rows:
            row.update(seconds=round(time.time() - t0, 2), llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0,
                       code_commit=commit, checkpoint_step=step, format="points_3d_dist", run_id=ck.parent.name,
                       instruction=P.prim_text(row.get("primitive") or seq[0]), suite=suite, mode=a.mode,
                       termination="oracle" if a.carry_rule == "dist8" else "oracle_carry_demo",
                       fresh_env=int(not a.reuse_env), objective=getattr(runner, "objective", ""),
                       z0=getattr(runner, "z0", ""))
            w.writerow(row)
            print(json.dumps({k: row.get(k) for k in ("task", "episode", "success", "steps", "primitive",
                                                       "prim_ok", "failed_at")}), flush=True)
        f.flush()
    f.close()
    env.close()


if __name__ == "__main__":
    main()
