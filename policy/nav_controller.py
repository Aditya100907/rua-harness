"""Classical base controller for navigation: run_skill(env, "navigate", target=...) (no learned policy).

The command is a target in the world frame, as the agent would give it:
  * a point (x, y, z) to stand in front of and face, at `standoff` metres, approached along `approach_yaw` (the
    heading the robot should end with) when given, otherwise along the line from the robot to the point; or
  * a goal base pose (x, y, yaw), driven to directly.
Odometry is the robot's own base pose (the 16-number state, slots 0:7); no map, no images. The base is
holonomic (action dims 0, 1 = forward and left velocity, 2 = yaw rate, measured: about 0.5 m/s and 1.2 rad/s
per unit; commands below about 0.3 barely move it). A P-controller on the goal error in the robot frame,
saturated at `vmax` with a floor of `vmin` (deadband), yaw at the same time.

Benchmark on NavigateKitchen (grading: env._check_success, never fed to the controller):
    python -m policy.nav_controller --mode pose --episodes 100      # goal = env.target_pos / target_ori
    python -m policy.nav_controller --mode point --episodes 100     # goal = a point 0.6 m ahead of that pose
`pose` gives the controller the same information as the learned sentence_goal command (an oracle command, as
commands_gt gives the point formats). `point` drops the heading: the controller faces the point from wherever
it arrives, which is what a pointed 3D target alone provides.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

from policy import paths, sim
from policy.variants import goal_features, yaw_of

STANDOFF = 0.6
BASE_CENTER_BACK = 0.2      # the base's collision box (0.7 x 0.5 m) is centred 0.2 m behind the base origin


def footprint_center(xy, yaw: float) -> np.ndarray:
    return np.asarray(xy, dtype=float)[:2] - BASE_CENTER_BACK * np.array([np.cos(yaw), np.sin(yaw)])


def standoff_pose(target_xyz, robot_xy, standoff: float = STANDOFF, approach_yaw: float | None = None):
    """(x, y, yaw) `standoff` metres in front of the target point, facing it."""
    t = np.asarray(target_xyz, dtype=float)[:2]
    if approach_yaw is None:
        d = t - np.asarray(robot_xy, dtype=float)[:2]
        approach_yaw = float(np.arctan2(d[1], d[0]))
    h = np.array([np.cos(approach_yaw), np.sin(approach_yaw)])
    p = t - standoff * h
    return np.array([p[0], p[1], approach_yaw])


SKIP_FIXTURES = ("Floor", "WallAccessory", "Window", "Accessory")


def occupancy(env, res: float = 0.05, inflate: float = 0.3, max_bottom: float = 1.0):
    """2D occupancy grid of the kitchen from the fixtures' footprints (a map from the simulator's model, a
    stand-in for a SLAM map; no object or goal information). Fixtures whose bottom is above `max_bottom` m
    (wall cabinets, hoods) do not block the base. Cells within `inflate` m of a footprint are blocked.
    Returns (grid bool [nx, ny], origin xy, res)."""
    from scipy.ndimage import binary_dilation
    polys = []
    for f in env.fixtures.values():
        if type(f).__name__ in SKIP_FIXTURES:
            continue
        try:
            p0, px, py, _ = [np.asarray(x, dtype=float) for x in f.get_ext_sites(relative=False)]
        except Exception:        # no exterior sites (Box, PanelCabinet): the box from position, size and yaw
            try:
                c, sz, rot = np.asarray(f.pos, float), np.asarray(f.size, float), float(getattr(f, "rot", 0.0))
            except Exception:
                continue
            R2 = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
            ex, ey = R2 @ [sz[0], 0], R2 @ [0, sz[1]]
            o = c[:2] - ex / 2 - ey / 2
            p0 = np.r_[o, c[2] - sz[2] / 2]
            px, py = np.r_[o + ex, p0[2]], np.r_[o + ey, p0[2]]
        if p0[2] > max_bottom:
            continue
        polys.append((p0[:2], px[:2] - p0[:2], py[:2] - p0[:2]))
    pts = np.concatenate([[o, o + a, o + b, o + a + b] for o, a, b in polys])
    lo, hi = pts.min(0) - 0.5, pts.max(0) + 0.5
    nx, ny = (np.ceil((hi - lo) / res)).astype(int)
    gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * res, lo[1] + (np.arange(ny) + 0.5) * res, indexing="ij")
    xy = np.stack([gx, gy], -1)
    occ = np.zeros((nx, ny), bool)
    for o, a, b in polys:
        m = np.stack([a, b], 1)
        if abs(np.linalg.det(m)) < 1e-9:           # a wall's zero-thickness side: thicken along its length
            continue
        uv = (xy - o) @ np.linalg.inv(m).T
        occ |= (uv[..., 0] >= 0) & (uv[..., 0] <= 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= 1)
    r = int(np.ceil(inflate / res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return binary_dilation(occ, structure=(xx ** 2 + yy ** 2) <= r * r), lo, res


def plan_path(env, start_xy, goal_xy, res: float = 0.05, inflate: float = 0.55, clear: float = 0.7):
    """A* on the occupancy grid (8-connected) from start to goal; cells within `clear` m of the start and the goal
    are free (the robot starts and ends next to furniture). Returns shortcut waypoints [k, 2] (world), ending at
    goal_xy, or None when there is no path."""
    import heapq
    occ, lo, res = occupancy(env, res, inflate)
    nx, ny = occ.shape
    cell = lambda p: tuple(np.clip(((np.asarray(p) - lo) / res).astype(int), 0, [nx - 1, ny - 1]))
    world = lambda c: lo + (np.asarray(c) + 0.5) * res
    s, g = cell(start_xy), cell(goal_xy)
    free = ~occ
    rr = int(np.ceil(clear / res))
    for c in (s, g):
        x0, x1, y0, y1 = max(0, c[0] - rr), min(nx, c[0] + rr + 1), max(0, c[1] - rr), min(ny, c[1] + rr + 1)
        xx, yy = np.mgrid[x0:x1, y0:y1]
        free[x0:x1, y0:y1] |= ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) <= rr * rr
    nb = [(dx, dy, np.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    dist, prev, pq = {s: 0.0}, {}, [(0.0, s)]
    h = lambda c: np.hypot(c[0] - g[0], c[1] - g[1])
    while pq:
        _, c = heapq.heappop(pq)
        if c == g:
            break
        for dx, dy, w in nb:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not free[n]:
                continue
            nd = dist[c] + w
            if nd < dist.get(n, 1e18):
                dist[n], prev[n] = nd, c
                heapq.heappush(pq, (nd + h(n), n))
    if g not in dist:
        return None
    path = [g]
    while path[-1] != s:
        path.append(prev[path[-1]])
    path = path[::-1]

    def visible(a, b):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        xs, ys = np.linspace(a[0], b[0], n + 1).round().astype(int), np.linspace(a[1], b[1], n + 1).round().astype(int)
        return bool(free[xs, ys].all())
    keep, i = [path[0]], 0
    while i < len(path) - 1:          # greedy shortcut: the farthest cell still in line of sight
        j = len(path) - 1
        while j > i + 1 and not visible(path[i], path[j]):
            j -= 1
        keep.append(path[j])
        i = j
    wps = np.array([world(c) for c in keep[1:]])
    wps[-1] = np.asarray(goal_xy, dtype=float)[:2]
    return wps


def holding(state: np.ndarray) -> bool:
    """Gripper closed on something: finger opening below 3 cm (reset 4.1 cm, fully open 8 cm, holding a straw
    about 2 cm in the DeliverStraw demos)."""
    return float(state[14] - state[15]) < 0.03


def base_command(state: np.ndarray, goal_pose, kp: float = 2.0, kw: float = 2.0, vmax: float = 1.0,
                 gripper: float = -1.0, vmin: float = 0.5, wmin: float = 0.3, tol: float = 0.04) -> np.ndarray:
    """12-number LeRobot action driving the base toward goal_pose (x, y, yaw); arm still, gripper held at
    `gripper` (-1 open, +1 closed)."""
    f = goal_features(state[0:2], yaw_of(state[3:7]), goal_pose[:2], float(goal_pose[2]))
    v = np.array([kp * f[0], kp * f[1]])
    n = np.linalg.norm(v)
    if n > vmax:
        v *= vmax / n
    elif 0 < n < vmin and f[4] > tol:       # the base barely moves below about 0.3 (measured): keep a floor
        v *= vmin / n
    e = float(np.arctan2(f[2], f[3]))
    w = float(np.clip(kw * e, -vmax, vmax))
    if abs(w) < wmin and abs(e) > 0.02:
        w = float(np.sign(e) * wmin)
    a = np.zeros(12)
    a[0], a[1], a[2] = v[0], v[1], w
    a[4], a[11] = 1.0, gripper         # base mode
    return a


def navigate(env, target=None, goal_pose=None, standoff: float = STANDOFF, approach_yaw: float | None = None,
             max_steps: int = 600, pos_tol: float = 0.05, yaw_tol: float = 0.03, stop_on_success: bool = True,
             obs: dict | None = None, replan: bool = False, gripper: float | None = None, on_step=None,
             unstick: bool = False, plan: bool = False, floor_tol: float = 0.04, block_window: int = 0) -> dict:
    """Drive to goal_pose, or to the standoff pose of `target`. Stops at the goal (own odometry), at
    `max_steps`, or (grading hook, as run_skill) when env._check_success() turns true.
    unstick: when the base has moved under 2 cm in the last 20 steps while still far from the goal (blocked by
    furniture), back off 0.3 m from the direction of travel and slide sideways for 1 s (alternating sides),
    then resume. Uses only the robot's own pose.
    block_window (chain fix 2, Dec 21): stop with reason "blocked" when the goal distance has shrunk by under 1 cm
    over the last block_window steps while short of the goal, and either within 0.3 m (where unstick never fires)
    or after 2 unstick tries; uses only the robot's own pose.
    plan: drive through the waypoints of plan_path (map from the fixtures' footprints) to the goal; the heading
    goal is the final one throughout."""
    if obs is None:
        obs = env._get_observations(force_update=True)
    st = sim.state16(obs)
    if goal_pose is None:
        if target is None:
            raise ValueError("navigate needs a target point or a goal pose")
        goal_pose = standoff_pose(target, st[0:2], standoff, approach_yaw)
    goal_pose = np.asarray(goal_pose, dtype=float)
    if gripper is None:                 # keep hold of whatever the gripper holds
        gripper = 1.0 if holding(st) else -1.0
    steps = 0
    wps = None
    if plan:      # back straight out 0.3 m first (the robot starts facing a fixture), then plan from there
        y0 = yaw_of(st[3:7])
        back = st[0:2] - 0.3 * np.array([np.cos(y0), np.sin(y0)])
        for _ in range(40):
            if np.linalg.norm(sim.state16(obs)[0:2] - back) < 0.05:
                break
            obs, _, _, _ = env.step(sim.lerobot_to_env_action(base_command(sim.state16(obs), [back[0], back[1], y0],
                                                                           gripper=gripper)))
            steps += 1
            if on_step is not None:
                on_step(env, steps)
        st = sim.state16(obs)
        wps = plan_path(env, footprint_center(st[0:2], yaw_of(st[3:7])), footprint_center(goal_pose[:2], goal_pose[2]))
        wps = list(wps[:-1]) if wps is not None else []
    success, reason = False, "max_steps"
    trail, escape, side, n_escape = [], [], 1.0, 0
    dh = []        # goal distance per step (block_window)
    path = []      # every 10 steps: base x, y (m), yaw (deg), goal distance (m), goal yaw error (deg); logged only
    while steps < max_steps:
        st = sim.state16(obs)
        trail.append(st[0:2].copy())
        if replan and target is not None and approach_yaw is None:
            goal_pose = standoff_pose(target, st[0:2], standoff, None)
        f = goal_features(st[0:2], yaw_of(st[3:7]), goal_pose[:2], float(goal_pose[2]))
        if steps % 10 == 0:
            path.append([round(float(st[0]), 3), round(float(st[1]), 3), round(float(np.degrees(yaw_of(st[3:7]))), 1),
                         round(float(f[4]), 3), round(float(np.degrees(np.arctan2(f[2], f[3]))), 1)])
        if f[4] < pos_tol and abs(np.arctan2(f[2], f[3])) < yaw_tol:
            reason = "at_goal"
            break
        dh.append(float(f[4]))
        if (block_window and not escape and len(dh) > block_window and dh[-block_window - 1] - dh[-1] < 0.01
                and (f[4] < 0.3 or n_escape >= 2)):
            reason = "blocked"
            break
        yaw = yaw_of(st[3:7])
        if wps and np.linalg.norm(footprint_center(st[0:2], yaw) - wps[0]) < 0.15:
            wps.pop(0)
        if wps:      # waypoints are for the footprint centre: the origin's sub-goal at the current heading
            o = wps[0] + BASE_CENTER_BACK * np.array([np.cos(yaw), np.sin(yaw)])
            sub = np.array([o[0], o[1], goal_pose[2]])
        else:
            sub = goal_pose
        if unstick and not escape and len(trail) > 20 and f[4] > 0.3 and \
                np.linalg.norm(trail[-1] - trail[-21]) < 0.02:
            n_escape += 1
            fwd = np.array([f[0], f[1]]) / max(1e-6, float(np.hypot(f[0], f[1])))   # toward the goal, robot frame
            left = np.array([-fwd[1], fwd[0]]) * side
            escape = [-0.6 * fwd] * 12 + [0.8 * left] * 20
            side, trail = -side, []
        if escape:
            act = base_command(st, sub, gripper=gripper, tol=floor_tol)
            act[0:2], act[2] = escape.pop(0), 0.0
        else:
            act = base_command(st, sub, gripper=gripper, tol=floor_tol)
        obs, _, _, _ = env.step(sim.lerobot_to_env_action(act))
        steps += 1
        if on_step is not None:
            on_step(env, steps)
        if env._check_success():
            success = True
            if stop_on_success:
                reason = "success_check"
                break
    st = sim.state16(obs)
    f = goal_features(st[0:2], yaw_of(st[3:7]), goal_pose[:2], float(goal_pose[2]))
    return {"status": "stopped", "reason": reason, "steps": steps, "robot_seconds": steps / 20, "obs": obs,
            "goal_pose": goal_pose.tolist(), "final_goal_dist_m": round(float(f[4]), 3),
            "final_goal_yaw_err_deg": round(float(np.degrees(np.arctan2(f[2], f[3]))), 1), "n_unstick": n_escape, "path": path,
            "grading_only": {"success": bool(success)}}


def main() -> None:
    from policy.nav_check import target_errors
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pose", "point"], default="pose")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--standoff", type=float, default=STANDOFF)
    ap.add_argument("--horizon", type=int, default=0)
    ap.add_argument("--note", default="")
    ap.add_argument("--unstick", action="store_true", help="back off and slide sideways when blocked")
    ap.add_argument("--plan", action="store_true", help="A* waypoints on a fixture-footprint map")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="explicit seeds instead of seed0..")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    task = "NavigateKitchen"
    ds = paths.task_dir(task)
    env = sim.make_env(ds, cams=None)
    H = a.horizon or paths.horizon(task)
    note = a.note or f"nav_controller_{a.mode}"
    out = Path(a.out) if a.out else paths.REPO / "results" / f"{dt.date.today()}_policy_only_{note}_{task}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    commit = paths.code_commit()
    rows, ok = [], 0
    seeds = a.seeds if a.seeds else [a.seed0 + i for i in range(a.episodes)]
    for i, seed in enumerate(seeds):
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        t0 = time.time()
        d0, _ = target_errors(env)
        tp, ty = np.asarray(env.target_pos, float), float(env.target_ori[2])
        if a.mode == "pose":
            r = navigate(env, goal_pose=[tp[0], tp[1], ty], max_steps=H, obs=obs, unstick=a.unstick, plan=a.plan)
        else:   # a point standoff metres ahead of the target pose; the heading is not given
            pt = [tp[0] + a.standoff * np.cos(ty), tp[1] + a.standoff * np.sin(ty), 0.9]
            r = navigate(env, target=pt, standoff=a.standoff, max_steps=H, obs=obs, replan=True, unstick=a.unstick, plan=a.plan)
        d, c = target_errors(env)
        s = int(r["grading_only"]["success"])
        ok += s
        row = {"task": task, "episode": i, "seed": seed, "success": s, "seconds": round(time.time() - t0, 2),
               "llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0, "code_commit": commit,
               "run_id": note, "condition": "classical_base_controller", "steps": r["steps"],
               "robot_seconds": r["robot_seconds"],
               "mode": a.mode, "unstick": int(a.unstick), "plan": int(a.plan), "n_unstick": r["n_unstick"], "reason": r["reason"], "target": env.target_fixture.name,
               "start_dist_m": round(d0, 3), "final_dist_m": round(d, 3), "final_cos": round(c, 4)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"NAVCTRL {task} mode={a.mode} unstick={int(a.unstick)}: {ok}/{len(seeds)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
