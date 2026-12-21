"""Base goal from perception for the ladder mode gated_home_base_seen (policy/ladder.py).

gated_home_base_oracle drove the base so the next fixture sits at its stock-reset offset, computed from the
fixture's simulator pose (journal Nov 29 21:20). This module gets the same goal from what the robot sees:

  1. look: the pointing model (policy/pointer.py, pointer_v1, trained on OpenCabinet / OpenDrawer handles among
     other parts) reads the step's sentence ("Open the left drawer.") on the left, right and wrist images and
     gives a pixel and a visibility probability per camera; the most visible camera whose pixel lifts wins.
  2. lift: that pixel goes to 3D with the camera's metric depth and its pose (camera extrinsics from the robot's
     own kinematics, as the commander does), then into the robot base frame with the base odometry.
  3. facing: the fixture front is the vertical plane around the point: depth pixels 3-20 cm around the point
     in the left and right cameras that see it unoccluded, lifted to 3D and pooled; RANSAC planes with a
     near-horizontal normal holding >= 25% of the points; the most face-on to the cameras on average wins
     (a side panel or wall is seen edge-on from one side; first try, largest plane only, picked side panels
     in 3 of 11 calibration resets). Normal oriented toward the cameras. No such plane (an object on the
     counter, 18/20 pick-place resets): keep the current heading (facing = heading + 180 deg).
     Its yaw psi is the fixture's outward facing.
  4. goal: the base pose that puts the seen handle at its median offset at stock resets, also measured by
     perception (`calibrate`, stock OpenCabinet / OpenDrawer resets, seeds 3000+, saved in
     policy/ladder_seen_offsets.json): forward x, left y and the facing relative to the robot heading,
     psi_rel. Goal heading = psi - psi_rel, goal position = handle - R(heading) [x, y].
  5. search: when no camera has visibility >= 0.5 (or the point does not lift), turn the base in place by
     +45, -45, +90, -90, +135, -135 deg from the start heading and look again (bounded: 6 turns).
  6. drive with policy/nav_controller.navigate (odometry only, no map), look again from the new pose and
     correct once if the goal moved by more than 5 cm or 5 deg and the new point is within 0.3 m of the first.

Simulator state is used only for grading: the oracle goal (ladder_home.choose_offset from the fixture's
simulator pose) is computed alongside and logged as goal_err_cm / goal_err_deg; it is never fed to the drive.

    python -m policy.base_seen calibrate --pointer CKPT --out policy/ladder_seen_offsets.json   # CPU, ~15 min
"""
from __future__ import annotations

import json
from pathlib import Path

import os

import numpy as np

OFFSETS_FILE = Path(__file__).with_name("ladder_seen_offsets.json")
CAMS = {"left": "robot0_agentview_left", "right": "robot0_agentview_right", "wrist": "robot0_eye_in_hand"}
VIS_MIN = 0.5            # pointer visibility probability below this in every camera = not in view
MAX_VIEW_ANGLE = np.radians(70)   # a fixture front is seen within this angle of face-on (side panels are not)
MAX_RANGE = 2.0          # a lifted point farther than this (m) from the base is rejected
SEARCH_TURNS = (45, -45, 90, -90, 135, -135)     # deg from the heading at the start of the search
TURN_MAX_STEPS = 80
NAV_MAX_STEPS = 300
REFINE_MAX_STEPS = 150
REFINE_POS, REFINE_YAW = 0.05, np.radians(5)
SAME_FIXTURE = 0.3

# task -> (stock env attribute of the fixture, pointer role whose point anchors the base goal)
SPEC = {"OpenCabinet": ("fxtr", "grasp"), "OpenDrawer": ("drawer", "grasp"),
        "TurnOnMicrowave": ("microwave", "grasp"), "PickPlaceCounterToCabinet": ("cab", "grasp")}
# PickPlaceCounterToCabinet anchors on the object (grasp), not the cabinet: at stock resets the pointer's place
# visibility for the cabinet is 0.000-0.025 in every camera (calibration job 35130292, 20/20 resets).

_OFFS: dict | None = None


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def offsets(file=None) -> dict:
    global _OFFS
    if file is not None:
        return json.loads(Path(file).read_text())
    if _OFFS is None:
        _OFFS = json.loads(OFFSETS_FILE.read_text())
    return _OFFS


# ------------------------------------------------------------------ geometry (pure numpy)
def plane_normal(pts: np.ndarray, rng=None, iters: int = 200, thr: float = 0.01, max_nz: float = 0.3,
                 view=None, max_angle: float = MAX_VIEW_ANGLE):
    """RANSAC plane through 3D points [N, 3] whose normal is near horizontal (|n_z| <= max_nz) and, given the
    horizontal viewing direction `view` (camera to point), within max_angle of face-on.
    Returns (unit normal, inlier fraction) or (None, 0)."""
    def ok(n):
        if abs(n[2]) > max_nz:
            return False
        if view is None:
            return True
        h, v = np.asarray(n[:2], float), np.asarray(view, float)[:2]
        return abs(h @ v) >= np.cos(max_angle) * np.linalg.norm(h) * np.linalg.norm(v)
    pts = np.asarray(pts, float)
    pts = pts[np.all(np.isfinite(pts), 1)]
    if len(pts) < 20:
        return None, 0.0
    rng = rng or np.random.default_rng(0)
    best, bn = None, 0
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if not ok(n):
            continue
        inl = np.abs((pts - a) @ n) < thr
        k = int(inl.sum())
        if k > bn:
            best, bn = inl, k
    if best is None or bn < 10:
        return None, 0.0
    q = pts[best]
    n = np.linalg.svd(q - q.mean(0))[2][-1]
    if not ok(n):
        return None, 0.0
    return n / np.linalg.norm(n), bn / len(pts)


def front_plane(pts: np.ndarray, p: np.ndarray, viewers: list, rng=None, iters: int = 300, thr: float = 0.01,
                min_frac: float = 0.25, max_nz: float = 0.3, max_angle: float = MAX_VIEW_ANGLE):
    """The fixture front around a seen part p: RANSAC over 3D points [N, 3] pooled from every camera that sees p.
    Candidate planes: near-horizontal normal, at least min_frac of the points, within max_angle of face-on for
    some viewer. Among them, the most face-on on average over the viewers wins (a side panel or wall is seen
    edge-on by at least one of the left / right cameras, a front by neither). Returns (unit normal, inlier
    fraction) or (None, 0)."""
    pts = np.asarray(pts, float)
    pts = pts[np.all(np.isfinite(pts), 1)]
    if len(pts) < 20 or not viewers:
        return None, 0.0
    rng = rng or np.random.default_rng(0)
    vd = [np.asarray(p, float)[:2] - np.asarray(v, float)[:2] for v in viewers]
    vd = [d / np.linalg.norm(d) for d in vd if np.linalg.norm(d) > 1e-6]

    def face(n):
        h = np.asarray(n[:2], float)
        h = h / max(np.linalg.norm(h), 1e-9)
        c = [abs(h @ d) for d in vd]
        return float(np.mean(c)), float(max(c))
    best = None
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if abs(n[2]) > max_nz:
            continue
        inl = np.abs((pts - a) @ n) < thr
        frac = inl.mean()
        if frac < min_frac:
            continue
        q = pts[inl]
        n = np.linalg.svd(q - q.mean(0))[2][-1]
        if abs(n[2]) > max_nz:
            continue
        mean_c, max_c = face(n)
        if max_c < np.cos(max_angle):
            continue
        key = (round(mean_c, 2), frac)
        if best is None or key > best[0]:
            best = (key, n / np.linalg.norm(n), float(frac))
    if best is None:
        return None, 0.0
    return best[1], best[2]


def facing_yaw(normal: np.ndarray, point: np.ndarray, viewer: np.ndarray) -> float:
    """Yaw of the plane normal's horizontal part, oriented toward the viewer (outward from the fixture)."""
    n = np.asarray(normal, float).copy()
    if n @ (np.asarray(viewer, float) - np.asarray(point, float)) < 0:
        n = -n
    return float(np.arctan2(n[1], n[0]))


def ring(u: int, v: int, r0: int = 5, r1: int = 26, step: int = 2, size: int = 256) -> np.ndarray:
    """Pixels (u, v) in an annulus around (u, v), inside the image."""
    du, dv = np.meshgrid(np.arange(-r1, r1 + 1, step), np.arange(-r1, r1 + 1, step))
    d = np.hypot(du, dv)
    m = (d >= r0) & (d <= r1)
    uv = np.stack([u + du[m], v + dv[m]], 1)
    return uv[(uv[:, 0] >= 0) & (uv[:, 0] < size) & (uv[:, 1] >= 0) & (uv[:, 1] < size)].astype(int)


def to_robot(base_xy, base_yaw: float, p_xy) -> np.ndarray:
    d = np.asarray(p_xy, float)[:2] - np.asarray(base_xy, float)[:2]
    c, s = np.cos(-base_yaw), np.sin(-base_yaw)
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])


def seen_offset(base_xy, base_yaw: float, p_xy, psi: float) -> tuple[float, float, float]:
    """(forward, left, psi_rel): the seen point in the robot frame and the facing relative to the heading."""
    x, y = to_robot(base_xy, base_yaw, p_xy)
    return float(x), float(y), wrap(psi - base_yaw)


def goal_from(p_xy, psi: float, off: dict) -> np.ndarray:
    """World base pose (x, y, yaw) that puts a point p_xy with facing psi at offset off {x, y, psi_rel}."""
    yb = wrap(psi - off["psi_rel"])
    R2 = np.array([[np.cos(yb), -np.sin(yb)], [np.sin(yb), np.cos(yb)]])
    p = np.asarray(p_xy, float)[:2] - R2 @ np.array([off["x"], off["y"]])
    return np.array([p[0], p[1], yb])


def choose(task: str, base_xy, p_xy, psi: float, file=None, side: str | None = None) -> tuple[dict, np.ndarray]:
    """The calibrated offset cluster whose goal is nearest to the robot, and that goal. With `side` ('left' /
    'right', from the sentence), only the cluster on that side of the robot (sign of y) when there is one."""
    best = None
    cl = offsets(file)[task]["clusters"]
    if side is not None:
        sel = [c for c in cl if (c["y"] > 0) == (side == "left")]
        cl = sel or cl
    for off in cl:
        g = goal_from(p_xy, psi, off)
        d = float(np.linalg.norm(g[:2] - np.asarray(base_xy, float)[:2]))
        if best is None or d < best[0]:
            best = (d, off, g)
    return best[1], best[2]


def goal_error(g, g_ref) -> tuple[float, float]:
    """(cm, deg) between two base poses."""
    return (round(100 * float(np.linalg.norm(np.asarray(g)[:2] - np.asarray(g_ref)[:2])), 1),
            round(float(np.degrees(abs(wrap(float(g[2]) - float(g_ref[2]))))), 1))


SPLIT_SIDES = ("OpenDrawer",)    # demos start with the drawer on either side; other fixtures sit in front


def clusters(xs: np.ndarray, split: bool = True) -> list[dict]:
    """Median (x, y, psi_rel) per side (sign of y) for each side holding >= 20% of the samples, or one pooled
    median with split=False (psi_rel: circular median)."""
    out = []
    xs = np.asarray(xs, float)
    for sgn in ((1, -1) if split else (0,)):
        m = (np.sign(xs[:, 1]) == sgn) | ((xs[:, 1] == 0) & (sgn == 1)) if split else np.ones(len(xs), bool)
        if m.mean() >= 0.2:
            w = xs[m, 2]
            c = float(np.arctan2(np.median(np.sin(w)), np.median(np.cos(w))))
            out.append({"x": float(np.median(xs[m, 0])), "y": float(np.median(xs[m, 1])),
                        "psi_rel": wrap(c + float(np.median([wrap(a - c) for a in w]))), "n": int(m.sum())})
    return out


# ------------------------------------------------------------------ perception (images, depth, own pose)
def base_pose(obs: dict) -> tuple[np.ndarray, float]:
    from policy.variants import yaw_of
    return np.asarray(obs["robot0_base_pos"], float)[:2], yaw_of(np.asarray(obs["robot0_base_quat"], float))


def perceive(env, obs: dict, pointer, sentence: str, rng=None, vis_min: float = VIS_MIN, role: str = "grasp") -> dict:
    """Look for the fixture part the sentence names. Cameras are tried in order of the pointer's visibility
    probability; the first with vis >= vis_min whose pixel lifts to a point within MAX_RANGE wins.
    Returns {found, cam, uv, conf (vis), peak, p (world 3D), psi, facing_ok, plane_frac, vis (per camera)}.
    Uses the camera images, depth and poses and the base odometry only."""
    from simlib.camera import views
    cams = [c for c in CAMS if f"{CAMS[c]}_image" in obs]
    vs = views(env, obs, [CAMS[c] for c in cams])
    vs = {c: vs[CAMS[c]] for c in cams}
    pred = pointer.point({c: v.rgb for c, v in vs.items()}, sentence, role)
    bxy, byaw = base_pose(obs)
    out = {"found": False, "conf": 0.0, "peak": 0.0, "cam": "", "uv": None, "p": None, "psi": None,
           "facing_ok": 0, "plane_frac": 0.0,
           "vis": {c: [round(pred[c]["vis"], 3), round(pred[c]["peak"], 3)] for c in pred}}
    for c in sorted(pred, key=lambda c: -pred[c]["vis"]):
        conf = pred[c]["vis"]
        if conf < vis_min or vs[c].depth is None:
            break
        u, v = int(round(np.clip(pred[c]["u"], 0, 255))), int(round(np.clip(pred[c]["v"], 0, 255)))
        p = np.asarray(vs[c].pixel_to_world([u, v]), float).reshape(3)
        if not np.all(np.isfinite(p)) or np.linalg.norm(p[:2] - bxy) > MAX_RANGE:
            continue
        cam_pos = vs[c].T_world_cam[:3, 3]
        pts, viewers = [], []
        for c2, v2 in vs.items():                # every camera with depth that sees p unoccluded
            if c2 == "wrist" or v2.depth is None:
                continue
            uv2, z2 = v2.world_to_pixel(p)
            u2, w2 = int(round(uv2[0])), int(round(uv2[1]))
            if z2 <= 0 or not (0 <= u2 < 256 and 0 <= w2 < 256):
                continue
            if np.linalg.norm(np.asarray(v2.pixel_to_world([u2, w2]), float).reshape(3) - p) > 0.05:
                continue
            q = v2.pixel_to_world(ring(u2, w2, r0=3, r1=30))
            dq = np.linalg.norm(q - p, axis=1)
            pts.append(q[(dq > 0.03) & (dq < 0.2)])   # the front around the part, not the part itself
            viewers.append(v2.T_world_cam[:3, 3])
        if not viewers:
            viewers = [cam_pos]
            q = vs[c].pixel_to_world(ring(u, v, r0=3, r1=30))
            dq = np.linalg.norm(q - p, axis=1)
            pts = [q[(dq > 0.03) & (dq < 0.2)]]
        n, frac = front_plane(np.concatenate(pts), p, viewers, rng)
        if n is not None:
            psi, ok = facing_yaw(n, p, np.mean(viewers, 0)), 1
        else:                                    # no front plane (e.g. an object on a counter): keep the heading
            psi, ok = wrap(byaw + np.pi), 0
        out.update(found=True, conf=round(conf, 3), peak=round(pred[c]["peak"], 3), cam=c, uv=[u, v], p=p, psi=psi,
                   facing_ok=ok, plane_frac=round(frac, 2), n_views=len(viewers))
        break
    if not out["found"]:
        out["conf"] = round(max(pred[c]["vis"] for c in pred), 3)
    return out


def turn_in_place(env, obs: dict, yaw: float, max_steps: int = TURN_MAX_STEPS) -> tuple[dict, int]:
    from policy.nav_controller import navigate
    bxy, _ = base_pose(obs)
    r = navigate(env, goal_pose=np.array([bxy[0], bxy[1], yaw]), max_steps=max_steps, obs=obs,
                 stop_on_success=False, gripper=-1.0)
    return r["obs"], r["steps"]


def search(env, obs: dict, pointer, sentence: str, turns=SEARCH_TURNS, role: str = "grasp"):
    """Look; if not found, turn in place through `turns` (deg from the start heading) until found.
    Returns (obs, percept, search_steps, looks)."""
    per = perceive(env, obs, pointer, sentence, role=role)
    looks, steps = 1, 0
    _, y0 = base_pose(obs)
    for d in turns:
        if per["found"]:
            break
        obs, n = turn_in_place(env, obs, wrap(y0 + np.radians(d)))
        steps += n
        per = perceive(env, obs, pointer, sentence, role=role)
        looks += 1
    return obs, per, steps, looks


def oracle_goal(task: str, obs: dict, fx, side: str | None = None) -> np.ndarray:
    """ORACLE (grading / labelled upper bound): base pose putting the fixture at its stock-reset offset from the
    fixture's simulator pose (ladder_starts.json for the ladder tasks, else this file's oracle_clusters)."""
    from policy import ladder_home
    if task in ladder_home.starts()["fixture_offsets"]:
        return ladder_home.choose_offset(task, obs, fx, side=side)[1]
    bxy, _ = base_pose(obs)
    gs = [ladder_home.base_goal(np.asarray(fx.pos, float)[:2], float(fx.rot), o)
          for o in offsets()[task]["oracle_clusters"]]
    return min(gs, key=lambda g: float(np.linalg.norm(g[:2] - bxy)))


def place_base_seen(env, obs: dict, task: str, sentence: str, pointer, fx=None) -> tuple[dict, dict]:
    """Drive the base so the seen part sits at its calibrated offset. fx (the step's fixture) is used only to
    log the oracle goal for grading. Returns (obs, cost)."""
    from policy.nav_controller import navigate
    cost = {"nav_steps": 0, "search_steps": 0, "looks": 0, "nav_reason": "-", "nav_err_m": "", "off_goal": "-",
            "goal_err_cm": "", "goal_err_deg": "", "seen_conf": "", "seen_cam": "", "facing_ok": "",
            "refined": 0, "seen_side": ""}
    role = SPEC.get(task, ("", "grasp"))[1]
    obs, per, ss, looks = search(env, obs, pointer, sentence, role=role)
    cost.update(search_steps=ss, nav_steps=ss, looks=looks, seen_conf=per["conf"], seen_cam=per["cam"])
    if not per["found"]:
        cost["nav_reason"] = "not_found"
        return obs, cost
    bxy, _ = base_pose(obs)
    off, goal = choose(task, bxy, per["p"], per["psi"])
    cost.update(off_goal=f"{off['x']:.2f}/{off['y']:.2f}/{np.degrees(off['psi_rel']):.0f}",
                facing_ok=per["facing_ok"])
    oracle = None
    if fx is not None:                                   # grading only
        oracle = oracle_goal(task, obs, fx)
    r = navigate(env, goal_pose=goal, max_steps=NAV_MAX_STEPS, obs=obs, stop_on_success=False, unstick=True,
                 gripper=-1.0)
    obs = r["obs"]
    cost["nav_steps"] += r["steps"]
    reason, err = r["reason"], r.get("final_goal_dist_m", "")
    p_first = per["p"]
    per2 = perceive(env, obs, pointer, sentence, role=role)        # look again from the new pose
    cost["looks"] += 1
    if per2["found"] and np.linalg.norm(per2["p"][:2] - p_first[:2]) < SAME_FIXTURE:
        bxy, _ = base_pose(obs)
        off2, g2 = choose(task, bxy, per2["p"], per2["psi"])
        if (np.linalg.norm(g2[:2] - goal[:2]) > REFINE_POS or abs(wrap(g2[2] - goal[2])) > REFINE_YAW):
            r = navigate(env, goal_pose=g2, max_steps=REFINE_MAX_STEPS, obs=obs, stop_on_success=False,
                         unstick=True, gripper=-1.0)
            obs = r["obs"]
            cost["nav_steps"] += r["steps"]
            reason, err = r["reason"], r.get("final_goal_dist_m", "")
            cost["refined"] = 1
            goal = g2
        per = per2
    cost.update(nav_reason=reason, nav_err_m=err)
    if oracle is not None:
        cost["goal_err_cm"], cost["goal_err_deg"] = goal_error(goal, oracle)
    bxy, byaw = base_pose(obs)
    cost["seen_side"] = "left" if to_robot(bxy, byaw, per["p"])[1] > 0 else "right"
    return obs, cost


# ------------------------------------------------------------------ v2 (gated_home_base_seen2, Nov 29 night)
# The v1 drawer failure (journal Nov 29 22:50): after step 2 of the cab chain the target drawer (the nearest
# top drawer) is straight ahead, the sentence says "left/right drawer", and the pointer's argmax lands on a
# drawer already beside the robot, so the robot barely moves. v2 keeps every strong peak of the pointer's map
# (not only the argmax) in every camera that sees the part, lifts each with depth, and takes the nearest one in
# front of the robot (the instance the plan means: the chain's fixture is the nearest of its type). The
# sentence's side word then picks the offset cluster (the side the drawer must end up on), as the oracle v2
# does. Search is capped at SEARCH2_MAX_STEPS turning steps in total.
FRONT_XMIN, FRONT_XMAX = 0.05, 1.5    # m, forward window of the robot frame (drawer handles sit ~0.15-0.25 m ahead)
PEAK_FRAC = 0.25                      # a peak must hold >= this fraction of its map's maximum
SEARCH2_TURNS = (45, -45)
SEARCH2_MAX_STEPS = 100
VIS2_MIN = 0.02      # v2 keeps peaks from cameras with low visibility too: the target drawer ahead is often seen
                     # only by the camera whose overall visibility is low (local probe, cab seeds, Nov 30)
# per task: camera visibility gate, height range of the named part (m; top-drawer handles sit at ~0.8 m) and
# lateral window (|left| m) for "in front". Drawers: the target is the nearest top drawer, straight ahead after the
# pick-place step; a drawer beside the robot (|left| ~0.35-0.8 m) is the v1 failure. Cabinets keep v1's gate.
PART2 = {"OpenDrawer": {"vis_min": VIS2_MIN, "z": (0.3, 1.0), "ymax": 0.3}}
PART2_DEFAULT = {"vis_min": VIS_MIN, "z": None, "ymax": None}


def peaks(prob: np.ndarray, frac: float = PEAK_FRAC, nms: int = 5) -> list[tuple[int, int, float]]:
    """Local maxima (row, col, p) of a [G, G] probability map holding >= frac of its maximum, highest first."""
    from scipy.ndimage import maximum_filter
    prob = np.asarray(prob, float)
    mx = maximum_filter(prob, size=nms, mode="constant")
    r, c = np.nonzero((prob == mx) & (prob >= frac * prob.max()) & (prob > 0))
    o = np.argsort(-prob[r, c])
    return [(int(r[i]), int(c[i]), float(prob[r[i], c[i]])) for i in o]


def refine_uv(prob: np.ndarray, r: int, c: int, size: int = 256) -> tuple[float, float]:
    """Soft-argmax over the 5 x 5 cells around (r, c), in pixel-index coordinates (as pointer.decode)."""
    G = prob.shape[0]
    r0, r1, c0, c1 = max(r - 2, 0), min(r + 3, G), max(c - 2, 0), min(c + 3, G)
    w = prob[r0:r1, c0:c1]
    rr, cc = np.mgrid[r0:r1, c0:c1]
    rf, cf = (w * rr).sum() / w.sum(), (w * cc).sum() / w.sum()
    return float((cf + 0.5) * size / G - 0.5), float((rf + 0.5) * size / G - 0.5)


def nearest_front(cands: list[dict], xmin: float = FRONT_XMIN, xmax: float = FRONT_XMAX,
                  ymax: float | None = None) -> dict | None:
    """The candidate (with robot-frame 'xy') nearest the base among those in the forward window."""
    ok = [c for c in cands if xmin <= c["xy"][0] <= xmax and (ymax is None or abs(c["xy"][1]) <= ymax)]
    if not ok:
        return None
    return min(ok, key=lambda c: (round(float(np.hypot(*c["xy"])), 2), -c["prob"]))


def _facing(vs: dict, p: np.ndarray, c: str, u: int, v: int, byaw: float, rng=None) -> tuple[float, int, float, int]:
    """Fixture facing around p (as perceive): (psi, facing_ok, plane_frac, n_views)."""
    pts, viewers = [], []
    for c2, v2 in vs.items():
        if c2 == "wrist" or v2.depth is None:
            continue
        uv2, z2 = v2.world_to_pixel(p)
        u2, w2 = int(round(uv2[0])), int(round(uv2[1]))
        if z2 <= 0 or not (0 <= u2 < 256 and 0 <= w2 < 256):
            continue
        if np.linalg.norm(np.asarray(v2.pixel_to_world([u2, w2]), float).reshape(3) - p) > 0.05:
            continue
        q = v2.pixel_to_world(ring(u2, w2, r0=3, r1=30))
        dq = np.linalg.norm(q - p, axis=1)
        pts.append(q[(dq > 0.03) & (dq < 0.2)])
        viewers.append(v2.T_world_cam[:3, 3])
    if not viewers:
        viewers = [vs[c].T_world_cam[:3, 3]]
        q = vs[c].pixel_to_world(ring(u, v, r0=3, r1=30))
        dq = np.linalg.norm(q - p, axis=1)
        pts = [q[(dq > 0.03) & (dq < 0.2)]]
    n, frac = front_plane(np.concatenate(pts), p, viewers, rng)
    if n is not None:
        return facing_yaw(n, p, np.mean(viewers, 0)), 1, round(frac, 2), len(viewers)
    return wrap(byaw + np.pi), 0, 0.0, len(viewers)


def lift_peaks(env, obs: dict, pointer, sentence: str, role: str = "grasp", vis_min: float = VIS2_MIN,
               z_range=None, frac: float = PEAK_FRAC) -> tuple[list[dict], dict, dict]:
    """One look: every peak of the pointer's map holding >= frac of its maximum, in every camera with vis >= vis_min,
    lifted to a world point with depth (within MAX_RANGE of the base, height in z_range). Returns (candidates
    {cam, u, v, p, prob, vis, xy (robot frame)}, camera views, heatmaps). Images, depth, camera poses, odometry."""
    from simlib.camera import views
    cams = [c for c in CAMS if f"{CAMS[c]}_image" in obs]
    vs = views(env, obs, [CAMS[c] for c in cams])
    vs = {c: vs[CAMS[c]] for c in cams}
    hm = pointer.heatmaps({c: v.rgb for c, v in vs.items()}, sentence, role)
    bxy, byaw = base_pose(obs)
    cands = []
    for c in hm:
        if hm[c]["vis"] < vis_min or vs[c].depth is None:
            continue
        for r, col, pr in peaks(hm[c]["prob"], frac=frac):
            u, v = refine_uv(hm[c]["prob"], r, col)
            u, v = int(round(np.clip(u, 0, 255))), int(round(np.clip(v, 0, 255)))
            p = np.asarray(vs[c].pixel_to_world([u, v]), float).reshape(3)
            if not np.all(np.isfinite(p)) or np.linalg.norm(p[:2] - bxy) > MAX_RANGE:
                continue
            if z_range is not None and not (z_range[0] <= p[2] <= z_range[1]):
                continue
            cands.append({"cam": c, "u": u, "v": v, "p": p, "prob": pr, "vis": hm[c]["vis"],
                          "xy": to_robot(bxy, byaw, p).tolist()})
    return cands, vs, hm


def perceive2(env, obs: dict, pointer, sentence: str, rng=None, vis_min: float = VIS2_MIN,
              role: str = "grasp", near=None, z_range=None, ymax: float | None = None) -> dict:
    """v2 look: every strong peak of the pointer's map in every camera with vis >= vis_min, lifted with depth;
    the nearest in front wins (with `near`, a world point: the candidate nearest it). Same return keys as perceive, plus n_cands and rank (0 = the highest peak).
    Images, depth, camera poses and odometry only."""
    cands, vs, hm = lift_peaks(env, obs, pointer, sentence, role=role, vis_min=vis_min, z_range=z_range)
    bxy, byaw = base_pose(obs)
    out = {"found": False, "conf": 0.0, "peak": 0.0, "cam": "", "uv": None, "p": None, "psi": None,
           "facing_ok": 0, "plane_frac": 0.0, "n_cands": 0, "rank": -1,
           "vis": {c: round(hm[c]["vis"], 3) for c in hm}}
    out["n_cands"] = len(cands)
    if not cands:
        out["conf"] = round(max(hm[c]["vis"] for c in hm), 3)
        return out
    if near is not None:
        best = min(cands, key=lambda c: float(np.linalg.norm(c["p"][:2] - np.asarray(near, float)[:2])))
    else:
        best = nearest_front(cands, ymax=ymax)
    if best is None:
        out["conf"] = round(max(hm[c]["vis"] for c in hm), 3)
        return out
    order = sorted(cands, key=lambda c: -c["prob"])
    psi, ok, frac, nv = _facing(vs, best["p"], best["cam"], best["u"], best["v"], byaw, rng)
    out.update(found=True, conf=round(best["vis"], 3), peak=round(best["prob"], 3), cam=best["cam"],
               uv=[best["u"], best["v"]], p=best["p"], psi=psi, facing_ok=ok, plane_frac=frac, n_views=nv,
               rank=order.index(best))
    return out


def search2(env, obs: dict, pointer, sentence: str, role: str = "grasp", turns=SEARCH2_TURNS,
            max_steps: int = SEARCH2_MAX_STEPS, part=None):
    """Look; if not found, turn in place through `turns` until found or max_steps turning steps are spent."""
    part = part or PART2_DEFAULT
    kw = dict(role=role, vis_min=part["vis_min"], z_range=part["z"], ymax=part["ymax"])
    per = perceive2(env, obs, pointer, sentence, **kw)
    looks, steps = 1, 0
    _, y0 = base_pose(obs)
    for d in turns:
        if per["found"] or steps >= max_steps:
            break
        obs, n = turn_in_place(env, obs, wrap(y0 + np.radians(d)), max_steps=max_steps - steps)
        steps += n
        per = perceive2(env, obs, pointer, sentence, **kw)
        looks += 1
    return obs, per, steps, looks


def place_base_seen2(env, obs: dict, task: str, sentence: str, pointer, fx=None) -> tuple[dict, dict]:
    """v2 of place_base_seen: perceive2 (nearest strong peak in front), side word of the sentence picks the
    offset cluster, search capped at SEARCH2_MAX_STEPS. fx is used only for grading (oracle goal, which fixture
    the seen point is on)."""
    from policy import ladder_home
    from policy.nav_controller import navigate
    cost = {"nav_steps": 0, "search_steps": 0, "looks": 0, "nav_reason": "-", "nav_err_m": "", "off_goal": "-",
            "goal_err_cm": "", "goal_err_deg": "", "seen_conf": "", "seen_cam": "", "facing_ok": "",
            "refined": 0, "seen_side": "", "n_cands": "", "rank": "", "seen_fx_cm": ""}
    role = SPEC.get(task, ("", "grasp"))[1]
    side = ladder_home.sentence_side(sentence)
    part = PART2.get(task, PART2_DEFAULT)
    if task == "OpenCabinet" and os.environ.get("RUA_SEEN2_CAB_VIS"):
        # research D43a follow-up: the pointer peaks on wall cabinets at the image edge with low per-camera
        # visibility, which the default gate drops (tuning seeds 7024/7032/7052: top peak = target, not found);
        # the map mode's tuned cabinet gate is VIS2_MIN
        part = dict(part, vis_min=float(os.environ["RUA_SEEN2_CAB_VIS"]))
    _, yaw0 = base_pose(obs)
    side_m = os.environ.get("RUA_SEEN2_DRAWER_SIDE", "")
    per = None
    if task == "OpenDrawer" and side_m and side in ("left", "right"):
        # research D43b: drawer identity. From the post-homing pose, among drawer-height peaks (0.3-1.0 m) of every
        # camera, take the nearest on the side the sentence names (left offset > -margin for "left", < margin for
        # "right"); the v2 rule's |left| <= 0.3 m window drops drawers beside the robot (demo offset ~0.46 m)
        cands, vs, hm = lift_peaks(env, obs, pointer, sentence, role=role, vis_min=part["vis_min"], z_range=(0.3, 1.0))
        mg = float(side_m)
        ok = [c_ for c_ in cands if c_["xy"][0] >= FRONT_XMIN - 0.3 and
              (c_["xy"][1] > -mg if side == "left" else c_["xy"][1] < mg)]
        if ok:
            bxy_, byaw_ = base_pose(obs)
            best = min(ok, key=lambda c_: (round(float(np.hypot(*c_["xy"])), 2), -c_["prob"]))
            psi_, okf, frac_, nv_ = _facing(vs, best["p"], best["cam"], best["u"], best["v"], byaw_)
            per = {"found": True, "conf": round(best["vis"], 3), "peak": round(best["prob"], 3), "cam": best["cam"],
                   "uv": [best["u"], best["v"]], "p": best["p"], "psi": psi_, "facing_ok": okf, "plane_frac": frac_,
                   "n_views": nv_, "n_cands": len(cands), "rank": 0}
            ss, looks = 0, 1
    if per is None:
        obs, per, ss, looks = search2(env, obs, pointer, sentence, role=role, part=part)
    cost.update(search_steps=ss, nav_steps=ss, looks=looks, seen_conf=per["conf"], seen_cam=per["cam"],
                n_cands=per["n_cands"], rank=per["rank"])
    backoff = float(os.environ.get("RUA_SEEN2_BACKOFF", "0") or 0)
    if not per["found"] and backoff > 0 and task == "OpenCabinet":
        # research D43a: a wall cabinet out of the cameras' vertical view; face the start heading, back off along
        # it, look once more (images, depth, odometry only)
        from policy.nav_controller import navigate as _nav
        if ss > 0:
            obs, n = turn_in_place(env, obs, yaw0)
            cost["nav_steps"] += n
        bxy0, _ = base_pose(obs)
        back = bxy0 - backoff * np.array([np.cos(yaw0), np.sin(yaw0)])
        rb = _nav(env, goal_pose=np.array([back[0], back[1], yaw0]), max_steps=80, obs=obs, stop_on_success=False,
                  unstick=True, gripper=-1.0)
        obs = rb["obs"]
        cost["nav_steps"] += rb["steps"]
        per = perceive2(env, obs, pointer, sentence, role=role, vis_min=part["vis_min"], z_range=part["z"])
        cost["looks"] += 1
        cost["backoff"] = 1 if per["found"] else -1
        cost.update(seen_conf=per["conf"], seen_cam=per["cam"], n_cands=per["n_cands"], rank=per["rank"])
    if not per["found"] and fx is not None:
        # grading only: what the pointer's strongest peak hit instead
        try:
            cands, _, _ = lift_peaks(env, obs, pointer, sentence, role=role, vis_min=0.0, z_range=None)
            if cands:
                b = max(cands, key=lambda c_: c_["prob"])
                near = min(env.fixtures.values(), key=lambda f_: float(np.linalg.norm(np.asarray(f_.pos, float)[:2] - b["p"][:2])))
                cost["nf_peak"] = f'{b["cam"]}:{b["u"]},{b["v"]}:{b["p"][0]:.2f},{b["p"][1]:.2f},{b["p"][2]:.2f}:{near.name}:{"target" if near is fx else "other"}'
            else:
                cost["nf_peak"] = "no_cands"
        except Exception as ex:
            cost["nf_peak"] = f"?{type(ex).__name__}"
    if not per["found"]:
        cost["nav_reason"] = "not_found"
        if ss > 0:                                       # face the way the robot faced before the search
            obs, n = turn_in_place(env, obs, yaw0)
            cost["nav_steps"] += n
        return obs, cost
    bxy, _ = base_pose(obs)
    snap_on = bool(os.environ.get("RUA_SEEN2_SNAP"))
    if snap_on:      # research D35 step 1: Manhattan prior (as the map mode): round the seen facing to the start grid
        per["psi"] = snap(per["psi"], yaw0)
    off, goal = choose(task, bxy, per["p"], per["psi"], side=side)
    cost.update(off_goal=f"{off['x']:.2f}/{off['y']:.2f}/{np.degrees(off['psi_rel']):.0f}",
                facing_ok=per["facing_ok"])
    # logging only: the query, the chosen pixel, its lifted 3D point and the base goal built from it
    cost.update(seen_query=sentence, seen_uv=f'{per["cam"]}:{(per.get("uv") or ["", ""])[0]},{(per.get("uv") or ["", ""])[1]}',
                seen_p=",".join(f"{float(v_):.3f}" for v_ in per["p"]),
                seen_goal=",".join(f"{float(v_):.3f}" for v_ in goal))
    oracle = None
    if fx is not None:                                   # grading only
        oracle = oracle_goal(task, obs, fx, side=side)
        cost["seen_fx_cm"] = round(100 * float(np.linalg.norm(per["p"][:2] - np.asarray(fx.pos, float)[:2])), 1)
        near = min(env.fixtures.values(), key=lambda f_: float(np.linalg.norm(np.asarray(f_.pos, float)[:2] - per["p"][:2])))
        cost["seen_fx_name"] = f'{near.name}:{"target" if near is fx else "other"}:target={fx.name}'
    r = navigate(env, goal_pose=goal, max_steps=NAV_MAX_STEPS, obs=obs, stop_on_success=False, unstick=True,
                 gripper=-1.0)
    obs = r["obs"]
    cost["nav_steps"] += r["steps"]
    reason, err = r["reason"], r.get("final_goal_dist_m", "")
    p_first = per["p"]
    # after the drive the part sits beside the robot (drawer) or ahead (cabinet): re-find the same point, not the
    # nearest in front, so take the candidate nearest the first point
    per2 = perceive2(env, obs, pointer, sentence, role=role, near=p_first, vis_min=part["vis_min"],
                     z_range=part["z"])
    cost["looks"] += 1
    if per2["found"] and np.linalg.norm(per2["p"][:2] - p_first[:2]) < SAME_FIXTURE:
        bxy, _ = base_pose(obs)
        if snap_on:
            per2["psi"] = snap(per2["psi"], yaw0)
        off2, g2 = choose(task, bxy, per2["p"], per2["psi"], side=side)
        if (np.linalg.norm(g2[:2] - goal[:2]) > REFINE_POS or abs(wrap(g2[2] - goal[2])) > REFINE_YAW):
            r = navigate(env, goal_pose=g2, max_steps=REFINE_MAX_STEPS, obs=obs, stop_on_success=False,
                         unstick=True, gripper=-1.0)
            obs = r["obs"]
            cost["nav_steps"] += r["steps"]
            reason, err = r["reason"], r.get("final_goal_dist_m", "")
            cost["refined"] = 1
            goal = g2
    cost.update(nav_reason=reason, nav_err_m=err)
    if oracle is not None:
        cost["goal_err_cm"], cost["goal_err_deg"] = goal_error(goal, oracle)
    bxy, byaw = base_pose(obs)
    cost["seen_side"] = "left" if to_robot(bxy, byaw, p_first)[1] > 0 else "right"
    return obs, cost


# ------------------------------------------------------------------ fixture map at the chain start (gated_home_base_map)
# seen2 (journal Nov 30 02:30) got accurate geometry at the seam (median 5 cm from the oracle2 goal) but the wrong
# fixture: after step 2 the pointer, asked for "the left/right drawer", sees the target drawer ahead only weakly.
# The map mode looks once at the chain start, where the sentences were written (the drawer's side word is its
# side at the start, the chain's fixture is the nearest of its type to the start pose), stores each named fixture
# as a world point and facing from the robot's own odometry, and at each seam drives to it without looking again.
MAP_TURNS = (45, -45, 90, -90)        # deg from the start heading, only while a named fixture has no candidate
MAP_TURNS_SIDE = (45, 90, 135)        # when every missing fixture's sentence names the same side: turn toward it
MAP_TURN_MAX_STEPS = 200              # turning steps in total for the look-around (then face the start heading)
MAP_TURN_STEP_CAP = 60                # steps per turn: at the start the base is close to the counter and a turn often
                                      # stalls until the cap (tuning: 200 of 223 steps spent in one blocked turn)
MAP_ALWAYS_FIRST = False              # tried on tuning seeds: always taking the first turn fixed 1 of 26 cab scenes
                                      # (7002) at ~200 more steps per episode; off
# Rules below were tuned on seeds 7000+ only (journal Nov 30, seam map entry), never on the test seeds 2000-2094.
# per task: camera visibility gate, height window of the named part (m), peak fraction. Drawers: z <= 0.9 m drops
# points on the counter top (0.92-0.97 m; tuning seed 7002 picked one).
# z >= 0.65 m drops lower drawers (handles 0.37-0.51 m; top-drawer handles 0.72-0.80 m on tuning seeds).
PART_MAP = {"OpenDrawer": {"vis_min": VIS2_MIN, "z": (0.65, 0.9), "frac": PEAK_FRAC},
            "OpenCabinet": {"vis_min": VIS2_MIN, "z": None, "frac": PEAK_FRAC}}
SIDE_MARGIN = 0.10    # m: a drawer named "right" may sit up to this far left of the start heading (and vice versa);
                      # the side word comes from the drawer centre's sign, ambiguous for a drawer straight ahead
                      # (tuning seeds 7004, 7007, 7017: |left| 0.03-0.06 m, missed), neighbours are >= 0.4 m apart
SNAP_FACING = True    # Manhattan prior: kitchen fixtures face along the axes the robot's start heading is aligned
                      # with (stock starts face a fixture squarely), so the seen facing is rounded to the start
                      # heading's 90-deg grid (plane fits at the start leaned 6-20 deg toward the viewing camera)


def snap(psi: float, yaw0: float) -> float:
    """psi rounded to the nearest of yaw0 + k * 90 deg."""
    return wrap(yaw0 + np.round(wrap(psi - yaw0) / (np.pi / 2)) * (np.pi / 2))


def pick_map(cands: list[dict], origin_xy, origin_yaw: float, side: str | None = None,
             margin: float = SIDE_MARGIN) -> dict | None:
    """Rule at the chain start: the candidate nearest the start pose (xy), on the side the sentence names (its left
    offset in the start frame, with `margin` m of slack) when it names one; ties to the stronger peak."""
    ok = []
    for c in cands:
        x, y = to_robot(origin_xy, origin_yaw, c["p"])
        if side is not None and (y < -margin if side == "left" else y > margin):
            continue
        ok.append((round(float(np.hypot(x, y)), 2), -c["prob"], id(c), c))
    return min(ok)[3] if ok else None


def map_fixtures(env, obs: dict, items: list, pointer, turns=MAP_TURNS, max_steps: int = MAP_TURN_MAX_STEPS,
                 parts=None) -> tuple[dict, dict, dict]:
    """Build the fixture map at the chain start. items: [(key, task, sentence)]. Look from the start pose; while a
    named fixture has no candidate (on its sentence's side), turn in place through `turns` (deg from the start
    heading, at most max_steps turning steps in total), then face the start heading again.
    Returns (obs, {key: entry}, cost {map_steps, map_looks}); entry: found, p (world 3D), psi (facing yaw),
    facing_ok, cam, look, n_cands, side, start (x, y, yaw of the start pose). Images, depth, odometry only."""
    parts = parts or PART_MAP
    origin_xy, yaw0 = base_pose(obs)
    pool = {k: [] for k, _, _ in items}
    sides = {k: _side(s) for k, _, s in items}
    looks, steps = 0, 0

    def look(o):
        nonlocal looks
        _, by = base_pose(o)
        for k, task, sent in items:
            part = parts.get(task, PART2_DEFAULT | {"frac": PEAK_FRAC})
            cands, vs, _ = lift_peaks(env, o, pointer, sent, role=SPEC.get(task, ("", "grasp"))[1],
                                      vis_min=part["vis_min"], z_range=part["z"], frac=part["frac"])
            for c in cands:
                c.update(vs=vs, look=looks, byaw=by)
            pool[k] += cands
        looks += 1

    def missing():
        return [k for k in pool if pick_map(pool[k], origin_xy, yaw0, sides[k]) is None]

    look(obs)
    turned = False
    if turns is MAP_TURNS:
        ms = {sides[k] for k in (missing() or list(pool))}     # turn toward the side the sentences name
        if len(ms) == 1 and None not in ms:
            turns = tuple(d if ms == {"left"} else -d for d in MAP_TURNS_SIDE)
    for j, d in enumerate(turns):
        if (not missing() and not (j == 0 and MAP_ALWAYS_FIRST)) or steps >= max_steps:
            break
        obs, n = turn_in_place(env, obs, wrap(yaw0 + np.radians(d)), max_steps=min(MAP_TURN_STEP_CAP, max_steps - steps))
        steps += n
        turned = True
        look(obs)
    if turned:                           # back to the start pose (position too: a stalled turn can drift)
        obs, n = return_to(env, obs, origin_xy, yaw0, max_steps=2 * MAP_TURN_STEP_CAP)
        steps += n
    fmap = {}
    for k, task, sent in items:
        best = pick_map(pool[k], origin_xy, yaw0, sides[k])
        e = {"found": best is not None, "p": None, "psi": None, "facing_ok": 0, "cam": "", "look": -1,
             "n_cands": len(pool[k]), "side": sides[k], "start": [float(origin_xy[0]), float(origin_xy[1]), yaw0]}
        if best is not None:
            psi, ok, _, _ = _facing(best["vs"], best["p"], best["cam"], best["u"], best["v"], best["byaw"])
            e.update(p=np.asarray(best["p"], float), psi=snap(psi, yaw0) if SNAP_FACING else psi, psi_raw=psi,
                     facing_ok=ok, cam=best["cam"], look=best["look"])
        fmap[k] = e
    return obs, fmap, {"map_steps": steps, "map_looks": looks}


def return_to(env, obs: dict, xy, yaw: float, max_steps: int) -> tuple[dict, int]:
    from policy.nav_controller import navigate
    r = navigate(env, goal_pose=np.array([xy[0], xy[1], yaw]), max_steps=max_steps, obs=obs, stop_on_success=False,
                 gripper=-1.0)
    return r["obs"], r["steps"]


def _side(sentence: str) -> str | None:
    from policy import ladder_home
    return ladder_home.sentence_side(sentence)


def map_goal(task: str, entry: dict, base_xy, side: str | None = None) -> tuple[dict, np.ndarray]:
    """Base goal that puts the mapped part at its offset (the demo offset as the cameras see the part:
    ladder_seen_offsets.json; cluster of the sentence's side). With SNAP_FACING the offset's relative facing is
    rounded to 90 deg as well (the demos face the fixture squarely: yaw_rel -90 deg in every demo)."""
    if not SNAP_FACING:
        return choose(task, base_xy, entry["p"], entry["psi"], side=side)
    cl = offsets()[task]["clusters"]
    sel = [c for c in cl if side is None or (c["y"] > 0) == (side == "left")] or cl
    best = None
    for off in sel:
        o = dict(off, psi_rel=snap(off["psi_rel"], 0.0))
        g = goal_from(entry["p"], entry["psi"], o)
        d = float(np.linalg.norm(g[:2] - np.asarray(base_xy, float)[:2]))
        if best is None or d < best[0]:
            best = (d, off, g)
    return best[1], best[2]


def place_base_map(env, obs: dict, task: str, entry: dict | None, side: str | None = None,
                   fx=None) -> tuple[dict, dict]:
    """At a seam: drive the base (odometry only, no new look) so the mapped part sits at its offset. fx is used
    only for grading (oracle2 goal). No map entry: no drive (homing only)."""
    from policy.nav_controller import navigate
    cost = {"nav_steps": 0, "search_steps": 0, "looks": 0, "nav_reason": "-", "nav_err_m": "", "off_goal": "-",
            "goal_err_cm": "", "goal_err_deg": "", "seen_conf": "", "seen_cam": "", "facing_ok": "",
            "refined": 0, "seen_side": side or "", "n_cands": "", "rank": "", "seen_fx_cm": ""}
    if not entry or not entry.get("found"):
        cost["nav_reason"] = "not_mapped"
        return obs, cost
    bxy, _ = base_pose(obs)
    off, goal = map_goal(task, entry, bxy, side)
    cost.update(off_goal=f"{off['x']:.2f}/{off['y']:.2f}/{np.degrees(off['psi_rel']):.0f}",
                facing_ok=entry["facing_ok"], seen_cam=entry["cam"], n_cands=entry["n_cands"])
    if fx is not None:                                   # grading only
        cost["goal_err_cm"], cost["goal_err_deg"] = goal_error(goal, oracle_goal(task, obs, fx, side=side))
        cost["seen_fx_cm"] = round(100 * float(np.linalg.norm(entry["p"][:2] - np.asarray(fx.pos, float)[:2])), 1)
    r = navigate(env, goal_pose=goal, max_steps=NAV_MAX_STEPS, obs=obs, stop_on_success=False, unstick=True,
                 gripper=-1.0)
    cost.update(nav_steps=r["steps"], nav_reason=r["reason"], nav_err_m=r.get("final_goal_dist_m", ""))
    return r["obs"], cost


# ------------------------------------------------------------------ calibration at stock resets
def calibrate(pointer_ckpt: str, n_resets: int = 20, seed0: int = 3000, device: str = "cpu",
              tasks=("OpenCabinet", "OpenDrawer")) -> dict:
    """Perceived (x, y, psi_rel) of the anchor point (SPEC role) at stock resets of each task (where the demos
    start), and the ORACLE fixture offset (simulator fixture pose, as ladder_starts.json) for the oracle mode.
    Also logs, for checking only, the perception error against the simulator part and fixture yaw."""
    from policy import ladder_home, paths, sim
    from policy.pointer import Pointer
    from simlib.truth import target_part
    pointer = Pointer(pointer_ckpt, device=device)
    out = {}
    for task in tasks:
        attr, role = SPEC[task]
        env = sim.make_env(paths.task_dir(task), cams=list(CAMS), size=256, depth=True)
        xs, rows, ors = [], [], []
        for i in range(n_resets):
            env.rng = np.random.default_rng(seed0 + i)
            obs = env.reset()
            lang = env.get_ep_meta().get("lang", "")
            per = perceive(env, obs, pointer, lang, vis_min=0.0, role=role)
            bxy, byaw = base_pose(obs)
            fx = getattr(env, attr)
            part = target_part(env, task)
            eef = np.asarray(obs["robot0_eef_pos"], float)
            if role == "place":
                h = np.asarray(part.dest_pos if part.dest_pos is not None else part.pos, float)
            else:
                pos = np.asarray(part.positions if getattr(part, "positions", None) is not None else [part.pos], float)
                h = pos[int(np.argmin(np.linalg.norm(pos - eef, axis=1)))]
            ors.append(ladder_home.fixture_offset(obs, fx))
            row = {"seed": seed0 + i, "lang": lang, "found": per["found"], "conf": per["conf"], "cam": per["cam"],
                   "vis_peak": per["vis"],
                   "truth_handle_robot": to_robot(bxy, byaw, h).round(3).tolist(),
                   "fx_yaw_rel_deg": round(float(np.degrees(wrap(float(fx.rot) - byaw))), 1)}
            if per["found"]:
                o = seen_offset(bxy, byaw, per["p"], per["psi"])
                row.update(seen=[round(o[0], 3), round(o[1], 3), round(float(np.degrees(o[2])), 1)],
                           handle_err_cm=round(100 * float(np.linalg.norm(per["p"] - h)), 1),
                           psi_minus_fx_rot_deg=round(float(np.degrees(wrap(per["psi"] - float(fx.rot)))), 1),
                           facing_ok=per["facing_ok"], plane_frac=per["plane_frac"], n_views=per["n_views"])
                xs.append(o)
            rows.append(row)
            print(task, json.dumps(row), flush=True)
        env.close()
        out[task] = {"n": len(xs), "n_resets": n_resets, "role": role,
                     "clusters": clusters(np.array(xs), split=task in SPLIT_SIDES) if xs else [],
                     "oracle_clusters": ladder_home._clusters(np.array(ors)), "rows": rows}
    out["note"] = ("seen anchor (pointer_v1 + depth) at stock resets, seeds %d+: x forward, y left (m), psi_rel = "
                   "fixture facing (depth-plane normal) minus robot heading (rad). rows: truth for checking only"
                   % seed0)
    return out


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "recluster"])
    ap.add_argument("--pointer", default="")
    ap.add_argument("--resets", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=3000)
    ap.add_argument("--tasks", nargs="+", default=["OpenCabinet", "OpenDrawer"])
    ap.add_argument("--merge", action="store_true", help="add these tasks to an existing --out file")
    ap.add_argument("--out", default=str(OFFSETS_FILE))
    a = ap.parse_args(argv)
    if a.cmd == "recluster":                  # recompute clusters from the saved rows (no simulator)
        res = json.loads(Path(a.out).read_text())
        for t, v in res.items():
            if isinstance(v, dict) and "rows" in v:
                xs = [[r["seen"][0], r["seen"][1], np.radians(r["seen"][2])] for r in v["rows"] if r.get("seen")]
                v["clusters"] = clusters(np.array(xs), split=t in SPLIT_SIDES)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print({t: v["clusters"] for t, v in res.items() if isinstance(v, dict) and "clusters" in v})
        return
    res = calibrate(a.pointer, a.resets, a.seed0, tasks=a.tasks)
    if a.merge and Path(a.out).exists():
        old = json.loads(Path(a.out).read_text())
        old.update(res)
        res = old
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
