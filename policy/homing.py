"""Home the arm before handing it to the policy.

The hand-off test (docs/research_journal.md, Nov 29 15:00) found that the policy loses 20 to 30 points when the
arm starts off the demo path (5 to 20 cm moves) and 31 points from the poses where HexaShell's agent left it.
This module drives the gripper back to a demo-like start pose first: the median frame-0 gripper pose in the
robot base frame over a task's training demos (state16 entries 7:10 position, 10:14 quaternion xyzw), using
the env's own arm controller (OSC_POSE deltas, base still), for at most `max_steps` steps.

numpy only (no scipy, no torch): HexaShell's RoboCasa Python imports it through policy/hexashell_tool/casa.py.

    python -m policy.homing compute --out policy/home_poses.json        # needs the datasets
    pose = homing.home_pose("OpenDrawer")                              # {"pos": [3], "quat": [4] xyzw, ...}
    res = homing.drive_home(step, get_state, pose)                     # {"home_steps", "home_err_cm", ...}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

POS_SCALE, ROT_SCALE = 0.05, 0.5      # OSC_POSE output_max (dataset controller config), as policy/handoff.py
HOME_FILE = Path(__file__).with_name("home_poses.json")
GRIP_OPEN, GRIP_CLOSED = -1.0, 1.0    # LeRobot action entry 11 (gripper_close): > 0 closes
ARM_MODE = -1.0                       # LeRobot action entry 4 (control_mode): -1 in every demo frame 0


# ------------------------------------------------------------------ quaternions (xyzw, as robosuite and scipy)
def quat_mul(a, b) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def quat_inv(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.array([-q[0], -q[1], -q[2], q[3]]) / np.dot(q, q)


def quat_to_rotvec(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    s = np.linalg.norm(q[:3])
    if s < 1e-12:
        return np.zeros(3)
    return q[:3] / s * 2.0 * np.arctan2(s, q[3])


def quat_mean(qs) -> np.ndarray:
    """Mean rotation of clustered quaternions: the principal eigenvector of sum q q^T (sign-free)."""
    qs = np.asarray(qs, dtype=np.float64)
    qs = qs / np.linalg.norm(qs, axis=1, keepdims=True)
    w, v = np.linalg.eigh(qs.T @ qs)
    m = v[:, -1]
    return m if m[3] >= 0 else -m


def pose_error(st, pos, quat) -> tuple[np.ndarray, np.ndarray]:
    """(position error [3] m, rotation error rotvec [3] rad), both in the base frame, goal minus current."""
    st = np.asarray(st, dtype=np.float64)
    e_p = np.asarray(pos, dtype=np.float64) - st[7:10]
    e_r = quat_to_rotvec(quat_mul(np.asarray(quat, dtype=np.float64), quat_inv(st[10:14])))
    return e_p, e_r


# ------------------------------------------------------------------ home poses
def frame0_pose(states0: np.ndarray) -> dict:
    """Median position and mean rotation of frame-0 states [N, 16], with their spread."""
    s = np.asarray(states0, dtype=np.float64)
    pos = np.median(s[:, 7:10], axis=0)
    quat = quat_mean(s[:, 10:14])
    d_pos = np.linalg.norm(s[:, 7:10] - pos, axis=1)
    d_rot = np.array([np.linalg.norm(pose_error(x, pos, quat)[1]) for x in s])
    return {"pos": pos.round(5).tolist(), "quat": quat.round(5).tolist(), "n": int(len(s)),
            "pos_spread_cm_median": round(100 * float(np.median(d_pos)), 2),
            "pos_spread_cm_p90": round(100 * float(np.quantile(d_pos, 0.9)), 2),
            "rot_spread_deg_median": round(float(np.degrees(np.median(d_rot))), 2),
            "gripper_qpos": np.median(s[:, 14:16], axis=0).round(4).tolist()}


def compute(tasks: list[str]) -> dict:
    """Frame-0 home pose per task from all of its demos (first parquet row each), plus "default" over all."""
    import pandas as pd
    from policy import paths
    from policy.data import episode_lengths
    out, every = {}, []
    for task in tasks:
        ds = paths.task_dir(task)
        rows = []
        for ep in range(len(episode_lengths(ds))):
            f = next(ds.glob(f"data/*/episode_{ep:06d}.parquet"))
            rows.append(np.asarray(pd.read_parquet(f, columns=["observation.state"])["observation.state"].iloc[0]))
        out[task] = frame0_pose(np.stack(rows))
        every += rows
        print(task, out[task], flush=True)
    out["default"] = frame0_pose(np.stack(every))
    return out


_POSES: dict | None = None


def home_pose(task: str | None, file: Path | str | None = None) -> dict:
    """The task's home pose, else the pooled "default" (composite and untrained tasks)."""
    global _POSES
    if file is not None:
        poses = json.loads(Path(file).read_text())
    else:
        if _POSES is None:
            _POSES = json.loads(HOME_FILE.read_text())
        poses = _POSES
    return dict(poses.get(task or "", poses["default"]), task=task if task in poses else "default")


# ------------------------------------------------------------------ driving there
def home_action(st, pos, quat, grip: float) -> np.ndarray:
    """One LeRobot-order action toward (pos, quat): arm deltas clipped to the controller's range, base still."""
    e_p, e_r = pose_error(st, pos, quat)
    a = np.zeros(12)
    a[4] = ARM_MODE
    a[5:8] = np.clip(e_p / POS_SCALE, -1, 1)
    a[8:11] = np.clip(e_r / ROT_SCALE, -1, 1)
    a[11] = grip
    return a


def grip_value(grip, st) -> float:
    """'open', 'close', 'keep' (closed when the fingers are under 3.5 cm apart; frame 0 has 4.2 cm) or a number."""
    if grip == "open":
        return GRIP_OPEN
    if grip == "close":
        return GRIP_CLOSED
    if grip == "keep":
        gap = float(st[14] - st[15])
        return GRIP_CLOSED if gap < 0.035 else GRIP_OPEN
    return float(grip)


def drive_home(step, get_state, pose: dict, grip="open", lift: float = 0.0, max_steps: int = 100,
               tol: float = 0.01, rot_tol: float = 0.05, settle: int = 5) -> dict:
    """Drive the gripper to `pose` with the arm controller.

    step(a12_lerobot) -> bool (False: the episode is over); get_state() -> state16. `lift` (m): first raise the
    gripper this far at its current rotation, then go home. Stops when within `tol` / `rot_tol` (then `settle`
    still steps, so the arm is at rest at hand-off) or after `max_steps` motion steps. Returns the cost."""
    st = np.asarray(get_state(), dtype=np.float64)
    g = grip_value(grip, st)
    e_p0, e_r0 = pose_error(st, pose["pos"], pose["quat"])
    goals = []
    if lift > 0:
        goals.append((st[7:10] + np.array([0.0, 0.0, lift]), st[10:14].copy()))
    goals.append((np.asarray(pose["pos"], dtype=np.float64), np.asarray(pose["quat"], dtype=np.float64)))
    steps, alive = 0, True
    for gi, (p, q) in enumerate(goals):
        while steps < max_steps and alive:
            e_p, e_r = pose_error(st, p, q)
            if np.linalg.norm(e_p) <= tol and np.linalg.norm(e_r) <= rot_tol:
                break
            alive = step(home_action(st, p, q, g)) is not False
            steps += 1
            st = np.asarray(get_state(), dtype=np.float64)
    moved = steps
    for _ in range(settle if alive else 0):
        a = np.zeros(12)
        a[4], a[11] = ARM_MODE, g
        alive = step(a) is not False
        steps += 1
        if not alive:
            break
    st = np.asarray(get_state(), dtype=np.float64)
    e_p, e_r = pose_error(st, pose["pos"], pose["quat"])
    return {"home_steps": steps, "home_move_steps": moved, "home_from_cm": round(100 * float(np.linalg.norm(e_p0)), 1),
            "home_from_deg": round(float(np.degrees(np.linalg.norm(e_r0))), 1),
            "home_err_cm": round(100 * float(np.linalg.norm(e_p)), 2),
            "home_err_deg": round(float(np.degrees(np.linalg.norm(e_r))), 2),
            "home_grip": g, "home_alive": bool(alive), "home_pose": pose.get("task", "")}


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compute"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--out", default=str(HOME_FILE))
    a = ap.parse_args(argv)
    if a.tasks is None:
        from robocasa.utils.dataset_registry import TARGET_TASKS
        a.tasks = list(TARGET_TASKS["atomic_seen"])
    Path(a.out).write_text(json.dumps(compute(a.tasks), indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
