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
FIXTURE_TASKS = {"OpenCabinet": "fxtr", "OpenDrawer": "drawer"}     # stock env attribute of the task's fixture
STARTS_TASKS = ["OpenCabinet", "OpenDrawer", "PickPlaceCounterToCabinet", "PickPlaceSinkToCounter",
                "TurnOnSinkFaucet"]

_STARTS: dict | None = None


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


def choose_offset(task: str, obs: dict, fx, file=None) -> tuple[dict, np.ndarray]:
    """The demo offset cluster (one per side of the robot when both sides occur) whose base pose is nearest."""
    bp = np.asarray(obs["robot0_base_pos"], float)[:2]
    best = None
    for off in starts(file)["fixture_offsets"][task]["clusters"]:
        g = base_goal(np.asarray(fx.pos, float)[:2], float(fx.rot), off)
        d = float(np.linalg.norm(g[:2] - bp))
        if best is None or d < best[0]:
            best = (d, off, g)
    return best[1], best[2]


def place_base(env, obs: dict, task: str, fx, max_steps: int = NAV_MAX_STEPS) -> tuple[dict, dict]:
    """ORACLE: drive the base so that fx sits at the task's demo-median offset. Returns (obs, cost)."""
    from policy.nav_controller import navigate
    x0, y0, w0 = fixture_offset(obs, fx)
    off, goal = choose_offset(task, obs, fx)
    r = navigate(env, goal_pose=goal, max_steps=max_steps, obs=obs, stop_on_success=False, unstick=True,
                 gripper=-1.0)
    obs = r["obs"]
    x1, y1, w1 = fixture_offset(obs, fx)
    return obs, {"nav_steps": r["steps"], "nav_reason": r["reason"], "nav_err_m": r["final_goal_dist_m"],
                 "off_before": f"{x0:.2f}/{y0:.2f}/{np.degrees(w0):.0f}",
                 "off_after": f"{x1:.2f}/{y1:.2f}/{np.degrees(w1):.0f}",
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


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["starts"])
    ap.add_argument("--demos", type=int, default=30)
    ap.add_argument("--resets", type=int, default=20)
    ap.add_argument("--out", default=str(STARTS_FILE))
    a = ap.parse_args(argv)
    Path(a.out).write_text(json.dumps(compute_starts(a.demos, a.resets), indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
