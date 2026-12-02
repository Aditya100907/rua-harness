"""Path commands (Adi item C): the formats other papers use, built on our data and recipe.

path_2d (HAMSTER / RT-Trajectory style): the gripper's path drawn on the agent-view image. Waypoints are the
  hindsight end-effector positions of the demo (world frame), simplified with Ramer-Douglas-Peucker in normalized
  image coordinates (eps 0.05, HAMSTER), re-projected into the camera every frame (our cameras ride the base).
  Drawing (fixed, logged here): a polyline LINE_PX wide whose colour runs from dark to bright red with time
  (RT-Trajectory's red = (t + 1) / T), a green circle (radius MARK_PX) where the gripper starts closing and a
  blue circle where it starts opening (the event colours both papers' text agrees on). The wrist image is not
  drawn on, as for points_2d. The text is kv_text, as for every point format.
path_3d (3D HAMSTER style, in our point-map input): the same waypoints in 3D (RDP eps EPS3_M in metres, at most
  MAX_WP), and the point-map image's channels become: closeness to the nearest waypoint (1 - d / 1.5 m), the
  normalized time of that waypoint, and height. The grasp and place points are always kept as waypoints, so this
  format contains points_3d_dist's information plus the motion between them.

At test time the path comes from one of two sources (eval flag): "demo" replays a held-out demo's scene and uses
its own hindsight path (the oracle path), or "planner" builds the path from the perfect command: the gripper now,
the grasp point (close), the place point (open) if there is one, else the grasp point moved by the task's median
demo displacement (an agent's sketch).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

EPS2 = 0.05            # RDP tolerance, normalized image units (HAMSTER)
EPS3_M = 0.025         # RDP tolerance in metres for path_3d
MAX_WP = 10
LINE_PX, MARK_PX = 2, 4
NOISE2 = 0.01          # HAMSTER training noise on waypoints (normalized units); none on gripper events


def ee_world(states: np.ndarray) -> np.ndarray:
    """[N, 16] states -> [N, 3] end-effector positions in the world frame."""
    return states[:, 0:3] + R.from_quat(states[:, 3:7]).apply(states[:, 7:10])


def gripper_events(actions: np.ndarray) -> list[tuple[int, str]]:
    """Frames where the gripper command (slot 11, > 0 closes) changes sign: [(t, 'close' | 'open')]."""
    g = np.asarray(actions)[:, 11] > 0
    out = []
    for t in range(1, len(g)):
        if g[t] != g[t - 1]:
            out.append((t, "close" if g[t] else "open"))
    return out


def rdp(pts: np.ndarray, eps: float, keep: set | None = None) -> list[int]:
    """Indices kept by Ramer-Douglas-Peucker (first and last always; `keep` indices always)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    if n <= 2:
        return list(range(n))
    keep = set(keep or ())

    def rec(i, j, out):
        a, b = pts[i], pts[j]
        ab = b - a
        L = np.linalg.norm(ab)
        seg = pts[i + 1:j]
        if len(seg) == 0:
            return
        if L < 1e-12:
            d = np.linalg.norm(seg - a, axis=1)
        else:
            t = np.clip(((seg - a) @ ab) / (L * L), 0, 1)
            d = np.linalg.norm(seg - (a + t[:, None] * ab), axis=1)
        k = int(np.argmax(d))
        forced = [m for m in range(i + 1, j) if m in keep]
        if d[k] > eps or forced:
            m = forced[0] if forced and d[k] <= eps else i + 1 + k
            out.add(m)
            rec(i, m, out)
            rec(m, j, out)

    out = {0, n - 1} | {k for k in keep if 0 <= k < n}
    rec(0, n - 1, out)
    return sorted(out)


def path_waypoints_3d(p_world: np.ndarray, events: list, eps: float = EPS3_M, max_wp: int = MAX_WP) -> dict:
    """Simplify a world path in 3D, always keeping the gripper-event frames. Returns {pts [K, 3], t [K] in [0, 1],
    ev [K] ('', 'close', 'open')}."""
    n = len(p_world)
    ev_t = {t: e for t, e in events}
    idx = rdp(p_world, eps, keep=set(ev_t))
    while len(idx) > max_wp and eps < 1.0:
        eps *= 1.5
        idx = rdp(p_world, eps, keep=set(ev_t))
    return {"pts": p_world[idx], "t": np.asarray(idx, float) / max(n - 1, 1), "ev": [ev_t.get(i, "") for i in idx]}


def path_waypoints_2d(uv: np.ndarray, events: list, eps: float = EPS2, size: int = 256) -> list[int]:
    """RDP on normalized pixel coordinates; returns kept indices (event frames always kept)."""
    return rdp(np.asarray(uv, float) / size, eps, keep={t for t, _ in events})


def draw_path(img: np.ndarray, uv: list, t: list, ev: list, line_px: int = LINE_PX, mark_px: int = MARK_PX) -> np.ndarray:
    """uv: [(u, v) or None] per waypoint (None = behind the camera). Red brightness = time; green circle = close,
    blue circle = open."""
    import cv2
    out = np.ascontiguousarray(img.copy())
    for k in range(len(uv) - 1):
        if uv[k] is None or uv[k + 1] is None:
            continue
        r = int(round(80 + 175 * float(t[k + 1])))
        p0 = (int(round(uv[k][0])), int(round(uv[k][1])))
        p1 = (int(round(uv[k + 1][0])), int(round(uv[k + 1][1])))
        cv2.line(out, p0, p1, (r, 0, 0), line_px, lineType=cv2.LINE_AA)
    for k, e in enumerate(ev):
        if e and uv[k] is not None:
            c = (0, 255, 0) if e == "close" else (0, 0, 255)
            cv2.circle(out, (int(round(uv[k][0])), int(round(uv[k][1]))), mark_px, c, -1, lineType=cv2.LINE_AA)
    return out


def path_dist_image(pm: np.ndarray, wps: np.ndarray, t: np.ndarray, pm_range: float = 1.5) -> np.ndarray:
    """[3, H, W] base-frame xyz + base-frame waypoints [K, 3] with times [K] -> uint8 [H, W, 3]: closeness to the
    nearest waypoint (0-1.5 m -> 255-0), that waypoint's time, height (as variants.distmap_to_image)."""
    xyz = np.nan_to_num(pm.transpose(1, 2, 0), nan=1e3)
    H, W = xyz.shape[:2]
    if len(wps) == 0:
        c0 = np.zeros((H, W)); c1 = np.zeros((H, W))
    else:
        d = np.linalg.norm(xyz[:, :, None, :] - np.asarray(wps)[None, None], axis=-1)      # [H, W, K]
        k = d.argmin(-1)
        c0 = np.clip(1 - d.min(-1) / 1.5, 0, 1)
        c1 = np.where(c0 > 0, np.asarray(t)[k], 0.0)
    c2 = np.clip((np.nan_to_num(pm[2], nan=-pm_range) + pm_range) / (2 * pm_range), 0, 1)
    return (np.stack([c0, c1, c2], -1) * 255).round().astype(np.uint8)


def planner_path(eef_world, grasp_world, place_world=None, move_world=None) -> dict:
    """The test-time sketch from a perfect command: gripper now -> grasp (close) -> place (open) or move end."""
    pts, ev = [np.asarray(eef_world, float), np.asarray(grasp_world, float)], ["", "close"]
    if place_world is not None:
        pts.append(np.asarray(place_world, float)); ev.append("open")
    elif move_world is not None:
        pts.append(np.asarray(move_world, float)); ev.append("")
    n = len(pts)
    return {"pts": np.stack(pts), "t": np.linspace(0, 1, n), "ev": ev}
