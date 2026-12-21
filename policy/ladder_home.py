"""Two more ways to reset between ladder steps (policy/ladder.py modes gated_home_joint, gated_home_base_oracle).

gated_home_joint: drive the 7 arm joints to the demo median initial joint configuration of the next step's task
  (robot state, from the demos' saved initial states; `starts` below), not only the gripper pose. The arm
  controller is OSC (Cartesian), so each step commands the gripper toward the forward kinematics of a joint
  goal one bounded step closer to the target configuration, and the OSC nullspace term (robosuite
  control_utils.nullspace_torques) is pointed at the target configuration for the duration, which resolves the
  one redundant degree of freedom. Cap 200 motion steps (twice gated_home's), stop within 0.05 rad (norm over
  the 7 joints) and 1 cm / 0.05 rad of the target gripper pose, then 5 still steps.

gated_home_base_oracle (ORACLE upper bound, not the system): Cartesian homing as gated_home, then, before an
  OpenCabinet or OpenDrawer step, drive the base (policy/nav_controller.navigate) to the pose that puts that
  step's fixture at its stock-reset median offset in the robot frame (forward, side, relative yaw; `starts`),
  computed from the fixture's simulator pose. The simulator pose is privileged: this measures what placing the
  base like the demos would buy, as the oracle retries did. Then home again (the arm can drift while driving).

Joint distances are logged in every homed mode (also plain gated_home) against the next task's demo median.

    python -m policy.ladder_home starts --out policy/ladder_starts.json      # needs the datasets (CPU, ~15 min)

Correction (Nov 29, 23:20 journal): the first ladder_starts.json had the same fixture offset in all 20 "stock
resets", because the stock resets ran right after sim.reset_to_episode, which leaves the last demo's episode
metadata set on the env (layout, style, fixture refs, robot base pose; robosuite set_ep_meta persists until
unset_ep_meta). Every reset rebuilt demo 29's kitchen. compute_starts now unsets it. Version 2 of the file
(policy/ladder_starts_v2.json, `starts2` below) takes the fixture offsets from the demos' own saved initial
states, one cluster per side word of the demo sentence ("left" / "right" drawer), with spread; the ladder
selects it with `--starts-file`. The oracle then picks the cluster whose side matches the step's sentence
(nearest cluster when the sentence names no side).

    python -m policy.ladder_home starts2 --tasks OpenDrawer --demos 150 --shard 0 --nshards 6 --out part_OpenDrawer_0.json
    python -m policy.ladder_home merge part_*.json --out policy/ladder_starts_v2.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

STARTS_FILE = Path(__file__).with_name("ladder_starts.json")
JOINT_MAX_STEPS = 200
JOINT_TOL = 0.05            # rad, norm over the 7 arm joints
JOINT_STEP = 0.15           # rad, largest per-joint change of the per-step joint goal
NAV_MAX_STEPS = 300
BLOCK_WINDOW = 30       # chain fix 2 (RUA_SEAM_FIX): no-progress window that ends a blocked drive (steps)
BACKOFF_M = 0.05        # chain fix 2: back-off after a blocked drive (m)
HOLD_STEPS = 4          # D34: arm-mode homing steps per hold (RUA_DRIVE_ARM_HOLD=k: one hold every k drive steps)
# Seam-drive arrival tolerance (research D28, Dec 01): the default 5 cm / 0.03 rad let long drives stop at the edge of the
# window with 3 deg of yaw, putting the fixture 8-11 cm off its demo offset (fix chain drawer: 0/22 pass vs 9/13 for
# short drives). RUA_NAV_TOL="pos,yaw" tightens it; the speed floor's tolerance shrinks with it (deadband).
import os
_tol = os.environ.get("RUA_NAV_TOL", "")
NAV_POS_TOL, NAV_YAW_TOL = (float(x) for x in _tol.split(",")) if _tol else (0.05, 0.03)
FIXTURE_TASKS = {"OpenCabinet": "fxtr", "OpenDrawer": "drawer"}     # stock env attribute of the task's fixture
STARTS_TASKS = ["OpenCabinet", "OpenDrawer", "PickPlaceCounterToCabinet", "PickPlaceSinkToCounter",
                "TurnOnSinkFaucet"]

# fixture whose offset the demos fix, per task (stock env attribute)
DEMO_FIXTURE = {"OpenCabinet": "fxtr", "OpenDrawer": "drawer", "TurnOnSinkFaucet": "sink",
                "PickPlaceCounterToCabinet": "cab", "PickPlaceSinkToCounter": "sink"}

_STARTS: dict | None = None


def set_starts_file(file: Path | str) -> None:
    """Use another offsets file (e.g. ladder_starts_v2.json) for every later starts() call."""
    global STARTS_FILE, _STARTS
    STARTS_FILE, _STARTS = Path(file), None


def sentence_side(sentence: str) -> str | None:
    """'left' / 'right' when the sentence names exactly one side, else None."""
    import re
    w = set(re.findall(r"\b(left|right)\b", (sentence or "").lower()))
    return w.pop() if len(w) == 1 else None


def starts(file: Path | str | None = None) -> dict:
    global _STARTS
    if file is not None:
        return json.loads(Path(file).read_text())
    if _STARTS is None:
        _STARTS = json.loads(STARTS_FILE.read_text())
    return _STARTS


def joint_target(task: str, file=None) -> np.ndarray:
    s = starts(file)
    return np.asarray(s["joints"].get(task, s["joints"]["default"])["demo_median"], float)


# ------------------------------------------------------------------ robot kinematics (robot state only)
def arm_ctrl(env):
    r = env.robots[0]
    return r.part_controllers[r.arms[0]]


def arm_qpos_idx(env) -> list[int]:
    return list(env.robots[0]._ref_arm_joint_pos_indexes)


def arm_q(env) -> np.ndarray:
    return np.asarray(env.sim.data.qpos[arm_qpos_idx(env)], float).copy()


def _site_pose(model, data, sid) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(data.site_xpos[sid], float).copy(), np.asarray(data.site_xmat[sid], float).reshape(3, 3).copy()


def fk(env, q: np.ndarray, scratch=None):
    """World pose (pos, 3x3 rot) of the arm controller's reference site with the arm at q and everything else as
    now. Uses a scratch MjData, so the live simulation is untouched."""
    import mujoco
    m = env.sim.model._model
    d = scratch if scratch is not None else mujoco.MjData(m)
    d.qpos[:] = env.sim.data.qpos
    d.qpos[arm_qpos_idx(env)] = q
    mujoco.mj_kinematics(m, d)
    return _site_pose(m, d, env.sim.model.site_name2id(arm_ctrl(env).ref_name))


def base_rot(obs: dict) -> np.ndarray:
    from scipy.spatial.transform import Rotation as R
    return R.from_quat(np.asarray(obs["robot0_base_quat"], float)).as_matrix()


def pose_err_base(env, obs, p_goal, R_goal) -> tuple[np.ndarray, np.ndarray]:
    """(position, rotation-vector) error goal minus current of the reference site, in the robot base frame
    (the OSC input frame), as homing.pose_error does for the gripper pose."""
    from scipy.spatial.transform import Rotation as R
    sid = env.sim.model.site_name2id(arm_ctrl(env).ref_name)
    p, Rc = _site_pose(None, env.sim.data, sid)
    Rb = base_rot(obs)
    e_p = Rb.T @ (np.asarray(p_goal) - p)
    e_r = Rb.T @ R.from_matrix(np.asarray(R_goal) @ Rc.T).as_rotvec()
    return e_p, e_r


def joint_goal(q: np.ndarray, q_t: np.ndarray, step: float = JOINT_STEP) -> np.ndarray:
    """One bounded step from q toward q_t (per joint at most `step` rad)."""
    return q + np.clip(q_t - q, -step, step)


def drive_joints(env, obs: dict, q_t: np.ndarray, max_steps: int = JOINT_MAX_STEPS, tol: float = JOINT_TOL,
                 settle: int = 5, grip: float = -1.0) -> tuple[dict, dict]:
    """Drive the arm to joint configuration q_t through the OSC controller (see module doc). Returns (obs, cost)."""
    import mujoco
    from policy import homing, sim
    ctrl = arm_ctrl(env)
    init0 = np.array(ctrl.initial_joint, float).copy()
    scratch = mujoco.MjData(env.sim.model._model)
    p_t, R_t = fk(env, q_t, scratch)
    q = arm_q(env)
    j0 = float(np.linalg.norm(q_t - q))
    e_p0, e_r0 = pose_err_base(env, obs, p_t, R_t)
    ctrl.initial_joint = np.asarray(q_t, float).copy()           # nullspace target during homing
    steps = 0
    try:
        while steps < max_steps:
            q = arm_q(env)
            e_p, e_r = pose_err_base(env, obs, p_t, R_t)
            if np.linalg.norm(q_t - q) <= tol and np.linalg.norm(e_p) <= 0.01 and np.linalg.norm(e_r) <= 0.05:
                break
            p_g, R_g = fk(env, joint_goal(q, q_t), scratch)
            g_p, g_r = pose_err_base(env, obs, p_g, R_g)
            a = np.zeros(12)
            a[4] = homing.ARM_MODE
            a[5:8] = np.clip(g_p / homing.POS_SCALE, -1, 1)
            a[8:11] = np.clip(g_r / homing.ROT_SCALE, -1, 1)
            a[11] = grip
            obs = env.step(sim.lerobot_to_env_action(a))[0]
            steps += 1
        moved = steps
        for _ in range(settle):
            a = np.zeros(12)
            a[4], a[11] = homing.ARM_MODE, grip
            obs = env.step(sim.lerobot_to_env_action(a))[0]
            steps += 1
    finally:
        ctrl.initial_joint = init0
    e_p, e_r = pose_err_base(env, obs, p_t, R_t)
    return obs, {"home_steps": steps, "home_move_steps": moved, "home_cap": int(moved >= max_steps),
                 "joint_from_rad": round(j0, 3), "joint_err_rad": round(float(np.linalg.norm(q_t - arm_q(env))), 3),
                 "jhome_from_cm": round(100 * float(np.linalg.norm(e_p0)), 1),
                 "jhome_err_cm": round(100 * float(np.linalg.norm(e_p)), 2),
                 "jhome_err_deg": round(float(np.degrees(np.linalg.norm(e_r))), 2)}


# ------------------------------------------------------------------ base placement (ORACLE: fixture sim pose)
def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def fixture_offset(obs: dict, fx) -> tuple[float, float, float]:
    """Fixture position in the robot frame (forward, left) and its yaw relative to the robot's heading."""
    from policy.variants import yaw_of
    bp = np.asarray(obs["robot0_base_pos"], float)
    yb = yaw_of(np.asarray(obs["robot0_base_quat"], float))
    d = np.asarray(fx.pos, float)[:2] - bp[:2]
    c, s = np.cos(-yb), np.sin(-yb)
    return float(c * d[0] - s * d[1]), float(s * d[0] + c * d[1]), wrap(float(fx.rot) - yb)


def base_goal(fx_xy, fx_yaw: float, off: dict) -> np.ndarray:
    """World base pose (x, y, yaw) that puts a fixture at (fx_xy, fx_yaw) at offset `off` (x, y, yaw_rel)."""
    yb = wrap(fx_yaw - off["yaw_rel"])
    R2 = np.array([[np.cos(yb), -np.sin(yb)], [np.sin(yb), np.cos(yb)]])
    p = np.asarray(fx_xy, float)[:2] - R2 @ np.array([off["x"], off["y"]])
    return np.array([p[0], p[1], yb])


def choose_offset(task: str, obs: dict, fx, file=None, side: str | None = None) -> tuple[dict, np.ndarray]:
    """The demo offset cluster (one per side of the robot when both sides occur) whose base pose is nearest, or,
    when `side` is given and the clusters carry side labels (v2 file), the cluster of that side."""
    bp = np.asarray(obs["robot0_base_pos"], float)[:2]
    best = None
    cl = starts(file)["fixture_offsets"][task]["clusters"]
    if side is not None and any(c.get("side") == side for c in cl):
        cl = [c for c in cl if c.get("side") == side]
    for off in cl:
        g = base_goal(np.asarray(fx.pos, float)[:2], float(fx.rot), off)
        d = float(np.linalg.norm(g[:2] - bp))
        if best is None or d < best[0]:
            best = (d, off, g)
    return best[1], best[2]


def place_base(env, obs: dict, task: str, fx, max_steps: int = NAV_MAX_STEPS,
               side: str | None = None, plan: bool = False) -> tuple[dict, dict]:
    """ORACLE: drive the base so that fx sits at the task's demo-median offset (of `side` when given and the
    offsets file has side clusters). Returns (obs, cost)."""
    from policy.nav_controller import navigate
    x0, y0, w0 = fixture_offset(obs, fx)
    off, goal = choose_offset(task, obs, fx, side=side)
    hold_k = int(os.environ.get("RUA_DRIVE_ARM_HOLD", "0") or 0)
    hold = {"n": 0}

    log_contacts = bool(os.environ.get("RUA_DRIVE_CONTACTS"))
    contacts = {}

    def on_step(e, k):
        if log_contacts:
            # research D34b (grading only): robot geoms touching anything else during the drive, counted per step
            m, d = e.sim.model, e.sim.data
            for i in range(d.ncon):
                c = d.contact[i]
                n1, n2 = m.geom_id2name(c.geom1) or "", m.geom_id2name(c.geom2) or ""
                r1, r2 = n1.startswith(("robot0_", "gripper0_", "mobilebase0_")), n2.startswith(("robot0_", "gripper0_", "mobilebase0_"))
                if r1 == r2:
                    continue
                rob, oth = (n1, n2) if r1 else (n2, n1)
                part = "base" if rob.startswith("mobilebase0_") else ("gripper" if rob.startswith("gripper0_") else "arm")
                key = f"{part}>{oth.split('_')[0] if oth else 'unnamed'}:{oth[:40]}"
                contacts[key] = contacts.get(key, 0) + 1
        # research D34: the arm is not held while the base drives (a long drive moves it 25-39 cm); every hold_k
        # drive steps, a few arm-mode homing steps put it back (robot state only)
        if hold_k and k % hold_k == 0:
            from policy import homing, sim
            box = {"o": e._get_observations(force_update=True)}

            def _st(a12):
                box["o"] = e.step(sim.lerobot_to_env_action(a12))[0]
                return True
            r_ = homing.drive_home(_st, lambda: sim.state16(box["o"]), homing.home_pose(None), grip="open",
                                   max_steps=HOLD_STEPS, settle=0)
            hold["n"] += r_.get("home_move_steps", 0)
    fix = bool(os.environ.get("RUA_SEAM_FIX"))
    r = navigate(env, goal_pose=goal, max_steps=max_steps, obs=obs, stop_on_success=False, unstick=True,
                 gripper=-1.0, plan=plan, pos_tol=NAV_POS_TOL, yaw_tol=NAV_YAW_TOL,
                 floor_tol=min(0.04, 0.8 * NAV_POS_TOL), on_step=on_step if (hold_k or log_contacts) else None,
                 block_window=BLOCK_WINDOW if fix else 0)
    if hold_k:
        r["obs"] = env._get_observations(force_update=True)
    obs = r["obs"]
    backoff = 0
    if fix and r["reason"] == "blocked":
        # chain fix 2: the base is pressed against something (in the Dec 21 probes: an open cabinet door of the
        # target's stack); back straight off BACKOFF_M so the arm can home without hitting it (own pose only)
        from policy import sim
        from policy.nav_controller import base_command
        from policy.variants import yaw_of
        st = sim.state16(obs)
        y0 = yaw_of(st[3:7])
        back = st[0:2] - BACKOFF_M * np.array([np.cos(y0), np.sin(y0)])
        for _ in range(30):
            if np.linalg.norm(sim.state16(obs)[0:2] - back) < 0.01:
                break
            obs = env.step(sim.lerobot_to_env_action(base_command(sim.state16(obs), [back[0], back[1], y0],
                                                                  gripper=-1.0)))[0]
            backoff += 1
        r["steps"] += backoff
    x1, y1, w1 = fixture_offset(obs, fx)
    return obs, {"nav_steps": r["steps"], "nav_reason": r["reason"], "nav_err_m": r["final_goal_dist_m"],
                 "nav_yaw_err_deg": r.get("final_goal_yaw_err_deg"), "nav_backoff_steps": backoff, "n_unstick": r.get("n_unstick"),
                 "nav_path": r.get("path", []), "goal_pose": [round(float(v), 3) for v in r.get("goal_pose", [])],
                 "hold_steps": hold["n"],
                 "contacts": ";".join(f"{k}={v}" for k, v in sorted(contacts.items(), key=lambda kv: -kv[1])[:6]),
                 "off_before": f"{x0:.2f}/{y0:.2f}/{np.degrees(w0):.0f}",
                 "off_after": f"{x1:.3f}/{y1:.3f}/{np.degrees(w1):.1f}",
                 "off_goal": f"{off['x']:.2f}/{off['y']:.2f}/{np.degrees(off['yaw_rel']):.0f}"}


# ------------------------------------------------------------------ demo and stock-reset starts
def _clusters(xs: np.ndarray) -> list[dict]:
    """Median offset per side (sign of y) for each side holding >= 20% of the samples."""
    out = []
    for sgn in (1, -1):
        m = (np.sign(xs[:, 1]) == sgn) | ((xs[:, 1] == 0) & (sgn == 1))
        if m.mean() >= 0.2:
            out.append({"x": float(np.median(xs[m, 0])), "y": float(np.median(xs[m, 1])),
                        "yaw_rel": float(np.median(xs[m, 2])), "n": int(m.sum())})
    return out


def compute_starts(n_demos: int = 30, n_resets: int = 20, seed0: int = 3000) -> dict:
    from policy import ladder, paths, sim
    joints, offsets, every = {}, {}, []
    for task in STARTS_TASKS:
        env = ladder.make_env(task, None)
        demo = []
        for ep in range(n_demos):
            sim.reset_to_episode(env, paths.task_dir(task), ep)
            demo.append(arm_q(env))
        stock, offs = [], []
        env.unset_ep_meta()          # else every reset rebuilds the last demo's kitchen (the v1 bug)
        for i in range(n_resets):
            env.rng = np.random.default_rng(seed0 + i)
            obs = env.reset()
            stock.append(arm_q(env))
            if task in FIXTURE_TASKS:
                offs.append(fixture_offset(obs, getattr(env, FIXTURE_TASKS[task])))
        demo, stock = np.array(demo), np.array(stock)
        med = np.median(demo, axis=0)
        joints[task] = {"demo_median": med.round(5).tolist(), "n_demos": len(demo),
                        "demo_spread_rad_median": round(float(np.median(np.linalg.norm(demo - med, axis=1))), 4),
                        "demo_spread_rad_max": round(float(np.linalg.norm(demo - med, axis=1).max()), 4),
                        "stock_median": np.median(stock, axis=0).round(5).tolist(),
                        "stock_to_demo_rad_median": round(float(np.median(np.linalg.norm(stock - med, axis=1))), 4)}
        every += list(demo)
        if offs:
            xs = np.array(offs)
            offsets[task] = {"n": len(xs), "clusters": _clusters(xs), "all": xs.round(3).tolist()}
        print(task, json.dumps(joints[task]), json.dumps(offsets.get(task, {}).get("clusters")), flush=True)
        env.close()
    every = np.array(every)
    joints["default"] = {"demo_median": np.median(every, axis=0).round(5).tolist(), "n_demos": len(every)}
    return {"joints": joints, "fixture_offsets": offsets,
            "note": "arm joints at demo frame 0 (saved initial states) and at stock reset; fixture (x forward, "
                    "y left, yaw_rel rad) in the robot frame at stock reset of that task (seeds %d+)" % seed0}


def fixture_offset_sim(obs: dict, env, fx) -> tuple[float, float, float]:
    """As fixture_offset, from the fixture root body's simulator pose (xpos, xmat) instead of the python object's
    pos / rot (after reset_to_episode the python object comes from the layout, the bodies from the demo's xml)."""
    try:
        bid = env.sim.model.body_name2id(fx.root_body)
    except Exception:
        return fixture_offset(obs, fx)
    from policy.variants import yaw_of
    p = np.asarray(env.sim.data.body_xpos[bid], float)
    Rm = np.asarray(env.sim.data.body_xmat[bid], float).reshape(3, 3)
    bp = np.asarray(obs["robot0_base_pos"], float)
    yb = yaw_of(np.asarray(obs["robot0_base_quat"], float))
    d = p[:2] - bp[:2]
    c, s_ = np.cos(-yb), np.sin(-yb)
    return float(c * d[0] - s_ * d[1]), float(s_ * d[0] + c * d[1]), wrap(float(np.arctan2(Rm[1, 0], Rm[0, 0])) - yb)


def _spread(xs: np.ndarray) -> dict:
    xs = np.asarray(xs, float)
    q = np.percentile(xs, [10, 25, 75, 90], axis=0)
    return {"p10": q[0].round(3).tolist(), "p25": q[1].round(3).tolist(), "p75": q[2].round(3).tolist(),
            "p90": q[3].round(3).tolist(),
            "mad": np.median(np.abs(xs - np.median(xs, 0)), 0).round(3).tolist()}


def side_clusters(xs: np.ndarray, sides: list) -> list[dict]:
    """One cluster per side word of the demo sentence ('left' / 'right'), or per sign of y when the sentences
    name no side (each side holding >= 20%). Median x, y, yaw_rel (circular), n, spread [x, y, yaw]."""
    xs = np.asarray(xs, float)
    out = []
    groups = []
    if any(s for s in sides):
        # a side word whose fixture sits on the other side of the robot (a few demos) is left out of the median
        for sd, sgn in (("left", 1), ("right", -1)):
            m = np.array([s == sd for s in sides]) & (np.sign(xs[:, 1]) == sgn)
            if m.any():
                groups.append((sd, m))
    else:
        for sgn, sd in ((1, "left"), (-1, "right")):
            m = (np.sign(xs[:, 1]) == sgn) | ((xs[:, 1] == 0) & (sgn == 1))
            if m.mean() >= 0.2:
                groups.append((sd + "_of_robot", m))
    for sd, m in groups:
        w = xs[m, 2]
        c = float(np.arctan2(np.median(np.sin(w)), np.median(np.cos(w))))
        out.append({"side": sd, "x": float(np.median(xs[m, 0])), "y": float(np.median(xs[m, 1])),
                    "yaw_rel": wrap(c + float(np.median([wrap(a - c) for a in w]))), "n": int(m.sum()),
                    "spread": _spread(np.c_[xs[m, :2], np.degrees([wrap(a - c) for a in w])])})
    return out


def collect_starts2(task: str, episodes: list[int], resets: list[int]) -> dict:
    """Raw rows for one task: demo frame-0 fixture offsets (sim body pose, robot frame) and arm joints for the
    given demo episodes, and fixture offsets at stock resets with the given seeds (episode metadata unset).
    Writes one JSON line per demo to stdout as it goes (progress)."""
    from policy import ladder, paths, sim
    env = ladder.make_env(task, None)
    attr = DEMO_FIXTURE[task]
    rows, stock = [], []
    for ep in episodes:
        try:
            obs = sim.reset_to_episode(env, paths.task_dir(task), ep)
        except Exception as e:                  # noqa: BLE001  (missing extras for an episode)
            print(task, ep, "skip", repr(e)[:120], flush=True)
            continue
        fx = getattr(env, attr)
        # the demo's saved sentence from its extras file (get_ep_meta() recomputes it from the live env, and
        # env._ep_meta gave the other side word for demo 0 in one local run)
        lang = sim.episode_extras(paths.task_dir(task), ep)[2].get("lang", "")
        o_sim, o_py = fixture_offset_sim(obs, env, fx), fixture_offset(obs, fx)
        rows.append({"ep": ep, "lang": lang, "side": sentence_side(lang) or "", "fixture": fx.name,
                     "fx_type": type(fx).__name__, "width": round(float(getattr(fx, "width", np.nan)), 3),
                     "off": np.round(o_sim, 4).tolist(), "q": arm_q(env).round(5).tolist(),
                     "py_minus_sim_cm": round(100 * float(np.hypot(o_py[0] - o_sim[0], o_py[1] - o_sim[1])), 2)})
        print(json.dumps({k: rows[-1][k] for k in ("ep", "side", "off")}), flush=True)
    env.unset_ep_meta()                         # the v1 bug: without this every reset rebuilds the last demo
    for seed in resets:
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        fx = getattr(env, attr)
        stock.append({"seed": seed, "off": np.round(fixture_offset_sim(obs, env, fx), 4).tolist(),
                      "side": sentence_side(env.get_ep_meta().get("lang", "")) or "", "fixture": fx.name})
    env.close()
    return {"task": task, "rows": rows, "stock": stock}


def summarize_starts2(task: str, rows: list[dict], stock: list[dict]) -> tuple[dict, dict, dict]:
    """(fixture_offsets entry, joints entry, stock_offsets entry) for one task from collected rows."""
    xs = np.array([r["off"] for r in rows])
    sides = [r["side"] for r in rows]
    w = xs[:, 2]
    c = float(np.arctan2(np.median(np.sin(w)), np.median(np.cos(w))))
    pooled = {"x": float(np.median(xs[:, 0])), "y_abs": float(np.median(np.abs(xs[:, 1]))),
              "yaw_rel": c, "n": len(xs), "spread": _spread(np.c_[xs[:, :2], np.degrees([wrap(a - c) for a in w])])}
    types = {}
    for r in rows:
        types[r["fx_type"]] = types.get(r["fx_type"], 0) + 1
    agree = [int((r["side"] == "left") == (r["off"][1] > 0)) for r in rows if r["side"]]
    fo = {"n": len(xs), "source": "demo frame 0 (extras states), fixture root body pose",
          "side_word_matches_sign_y": f"{sum(agree)}/{len(agree)}",
          "clusters": side_clusters(xs, sides), "pooled": pooled, "fx_types": types,
          "py_minus_sim_cm_max": max(r["py_minus_sim_cm"] for r in rows),
          "rows": [{k: v for k, v in r.items() if k != "q"} for r in rows]}
    qa = np.array([r["q"] for r in rows])
    med = np.median(qa, 0)
    jt = {"demo_median": med.round(5).tolist(), "n_demos": len(qa),
          "demo_spread_rad_median": round(float(np.median(np.linalg.norm(qa - med, axis=1))), 4)}
    st = {}
    if stock:
        sx = np.array([r["off"] for r in stock], float)
        st = {"n": len(stock), "seeds": f"{stock[0]['seed']}-{stock[-1]['seed']}",
              "clusters": side_clusters(sx, [r["side"] for r in stock]),
              "n_distinct": int(len({tuple(np.round(r["off"], 3)) for r in stock})), "all": stock}
    return fo, jt, st


def merge_parts(parts: list[str]) -> dict:
    """Merge collect_starts2 part files (any number of shards per task) into the v2 offsets file."""
    by = {}
    for f in parts:
        d = json.loads(Path(f).read_text())
        b = by.setdefault(d["task"], {"rows": [], "stock": []})
        b["rows"] += d["rows"]
        b["stock"] += d["stock"]
    out = {"joints": {}, "fixture_offsets": {}, "stock_offsets": {}}
    for task, b in sorted(by.items()):
        rows = sorted(b["rows"], key=lambda r: r["ep"])
        stock = sorted(b["stock"], key=lambda r: r["seed"])
        out["fixture_offsets"][task], out["joints"][task], out["stock_offsets"][task] = \
            summarize_starts2(task, rows, stock)
    allq = [np.asarray(v["demo_median"]) for v in out["joints"].values()]
    out["joints"]["default"] = {"demo_median": np.median(allq, 0).round(5).tolist(), "n_tasks": len(allq)}
    out["note"] = ("v2 (Nov 29): fixture (x forward, y left m, yaw_rel rad) in the robot frame at demo frame 0 "
                   "(saved initial states, fixture root body pose), one cluster per side word of the demo "
                   "sentence (side word and sign of y agree; or per sign of y when the sentences name no side); "
                   "stock_offsets: the same at stock resets with the episode metadata unset (the v1 bug)")
    return out


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["starts", "starts2", "merge"])
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--tasks", nargs="*", default=STARTS_TASKS)
    ap.add_argument("--demos", type=int, default=30)
    ap.add_argument("--resets", type=int, default=20)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default=str(STARTS_FILE))
    a = ap.parse_args(argv)
    if a.cmd == "starts2":
        eps = list(range(a.demos))[a.shard::a.nshards]
        res = collect_starts2(a.tasks[0], eps, list(range(3000, 3000 + a.resets)) if a.shard == 0 else [])
    elif a.cmd == "merge":
        res = merge_parts(a.parts)
    else:
        res = compute_starts(a.demos, a.resets)
    if Path(a.out).resolve() == Path(__file__).with_name("ladder_starts.json").resolve() and Path(a.out).exists():
        raise SystemExit("refusing to overwrite policy/ladder_starts.json (v1 record); write ladder_starts_v2.json")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
