"""LIBERO demos with moved object positions (research track R1, "make the policy obey the point").

MimicGen-style object-centric transfer of human demos to new layouts, in our LIBERO sim. Simulator truth is used
to generate training data only, never at test time. Design: APOLLO-Lab research note 393, steps 1-4; spec: 411.

Per attempt (one layout):
  1. Pick a human source demo (seeded), load its scene XML and first state (sim.reset_to_demo).
  2. New layout: move each movable object group in xy (free joints; an object resting on another movable object
     moves with it; one resting on a fixture, e.g. a bowl in a drawer, stays). The grasp object's group gets a
     radius inside the attempt's displacement bin (0-10, 10-20, 20-30 cm, round robin), every other group a radius
     uniform in [0, 30] cm, angle uniform. Rejects: new penetrating contacts (collision), objects that drop
     after settling (off_table), tip over (tipped) or slide (unstable), a pre-grasp or place hand pose out of the
     Panda's reach (geometric reach check, not IK), and the leakage guard (all objects within 5 cm of an eval
     layout).
  3. Transfer: the source demo is cut with policy.libero.prims.lift_frame (first touch with the object 3 cm up).
     Each source step gives a controller target pose (the eef pose at that state composed with the step's delta
     action, as MimicGen). pick = [0, L) is mapped through the grasp object's frame (source frame 0 -> new
     settled pose), place = [L, n) through the place target's frame (region site, else its body). Segments are
     joined by straight interpolation (linear position, slerp rotation) from the current achieved eef pose.
  4. Execute with LIBERO's OSC_POSE controller: each step's delta action is computed from the live eef pose to
     the next target (closed loop), gripper copied from the source. Stop at the first step where the task's goal
     predicate holds; keep the demo only then.
  5. Record the actions actually executed and the states in LIBERO's hdf5 layout (see write_demo).

Recorded convention, the same as LIBERO's human demos (see policy/libero/replay_test.py): states[t] is the
MuJoCo state before action t; obs[t] is taken after action t. The episode starts from the settled layout,
restored through the same path the replay test uses (scene XML + set_init_state), so replay starts exactly
where generation started.

Fields our training code needs (policy/libero/data.py, prims.py): data.attrs problem_info (language),
data/demo_i/actions, states, obs/ee_states, obs/gripper_states, obs/agentview_rgb, obs/eye_in_hand_rgb, and
attrs model_file (prims trace and the replay test). The points_3d_dist and sentence_pm formats also need point
maps and labels: run `LIBERO_DATA=<out> python -m policy.libero.prims trace ...` then `segment` / `pickplace`
on the generated files, as for human demos.

    python -m policy.libero.gen_demos classify --suites libero_spatial libero_object libero_goal
    python -m policy.libero.gen_demos generate --tasks libero_spatial/0 libero_object/0 \
        libero_goal/put_the_bowl_on_the_plate --attempts 20 --out DIR [--eval-layouts JSON] [--seed 0]
    python -m policy.libero.gen_demos replay --dir DIR [--n 10]
    python -m policy.libero.gen_demos summary --dir DIR
    python -m policy.libero.gen_demos merge --gen DIR --out DIR2 --tasks ...   # human + generated, one file per task

Output in DIR: <suite>/<task>_demo.hdf5 (kept demos, key demo_<attempt>), attempts/<suite>__<task>.jsonl (one row
per attempt), sheets/<suite>__<task>/{kept,rejected}_<attempt>_<reason>.png (first 3 of each, plus an mp4
per kept one), replay/<suite>__<task>.csv.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np

MAX_DISP_M = 0.30
BINS = ((0.0, 0.10, "0-10"), (0.10, 0.20, "10-20"), (0.20, 0.30, "20-30"))
GUARD_M = 0.05                 # leakage guard: a layout within 5 cm (every object) of an eval layout is rejected
POS_SCALE, ROT_SCALE = 0.05, 0.5   # robosuite OSC_POSE: action 1.0 = 5 cm, 0.5 rad (LIBERO's controller config)
INTERP_M, INTERP_RAD = 0.02, 0.10  # join interpolation: at most 2 cm and 0.1 rad per step
INTERP_MIN, INTERP_MAX = 3, 60
SETTLE = 15                    # no-op steps after moving objects
MAX_DRAWS = 30                 # layout redraws per attempt before "collision" (no physics stepped per draw)
PEN_M = 0.003                  # contact deeper than 3 mm between owners not touching in the source = collision
FALL_M, SLIDE_M, TIP_DEG = 0.03, 0.02, 25.0
SHOULDER_Z, REACH_MIN, REACH_MAX = 0.333, 0.25, 0.85   # Panda: link1 height over the base, usable reach radius
PREGRASP_BEFORE = 10           # the pre-grasp pose: 10 steps before first touch in the source
MAX_PLAN_STEPS = 700
SHEETS_PER_KIND = 3


# ================================================================ pure helpers (unit tested, numpy only)
def axisangle2mat(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def mat2quat(R) -> np.ndarray:
    """Rotation matrix -> unit quaternion (x, y, z, w), w >= 0 (robosuite order)."""
    R = np.asarray(R, np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def quat2mat(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat2axisangle(R) -> np.ndarray:
    q = mat2quat(R)
    s = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if s < 1e-12:
        return np.zeros(3)
    return q[:3] / s * 2.0 * math.acos(min(1.0, q[3]))


def rot_angle(R) -> float:
    return float(np.linalg.norm(mat2axisangle(R)))


def pose(p, R) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R, np.float64), np.asarray(p, np.float64)
    return T


def pose_inv(T) -> np.ndarray:
    R, p = T[:3, :3], T[:3, 3]
    return pose(-R.T @ p, R.T)


def transfer(poses: np.ndarray, frame_src: np.ndarray, frame_new: np.ndarray) -> np.ndarray:
    """[N, 4, 4] world poses recorded relative to an object at frame_src -> the same relative poses with the
    object at frame_new: T_new = F_new F_src^-1 T_src."""
    M = frame_new @ pose_inv(frame_src)
    return np.einsum("ij,njk->nik", M, np.asarray(poses))


def slerp(q0, q1, t: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, np.float64), np.asarray(q1, np.float64)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


def interp_steps(T0, T1, step_m: float = INTERP_M, step_rad: float = INTERP_RAD,
                 lo: int = INTERP_MIN, hi: int = INTERP_MAX) -> int:
    dp = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    da = rot_angle(T1[:3, :3] @ T0[:3, :3].T)
    return int(np.clip(math.ceil(max(dp / step_m, da / step_rad)), lo, hi))


def interpolate(T0, T1, n: int) -> np.ndarray:
    """n poses on the straight line from T0 to T1 (T0 excluded, T1 included): linear position, slerp rotation."""
    q0, q1 = mat2quat(T0[:3, :3]), mat2quat(T1[:3, :3])
    out = []
    for k in range(1, n + 1):
        t = k / n
        out.append(pose((1 - t) * T0[:3, 3] + t * T1[:3, 3], quat2mat(slerp(q0, q1, t))))
    return np.stack(out)


def source_targets(eef_pos, eef_R, actions, pos_scale=POS_SCALE, rot_scale=ROT_SCALE) -> np.ndarray:
    """Controller target pose of each source step: the eef pose at state t composed with delta action t
    (robosuite OSC: goal_pos = pos + scaled delta, goal_ori = R(scaled axis-angle) @ ori, world frame)."""
    out = np.zeros((len(actions), 4, 4))
    for t, a in enumerate(np.asarray(actions)):
        out[t] = pose(eef_pos[t] + a[:3] * pos_scale, axisangle2mat(a[3:6] * rot_scale) @ eef_R[t])
    return out


def pose_to_action(cur_p, cur_R, tgt: np.ndarray, grip: float, pos_scale=POS_SCALE, rot_scale=ROT_SCALE) -> np.ndarray:
    """Delta action from the live eef pose to a target pose. Each 3-vector is scaled down as a whole (direction
    kept) when a component would leave [-1, 1]."""
    dp = (tgt[:3, 3] - np.asarray(cur_p)) / pos_scale
    dr = mat2axisangle(tgt[:3, :3] @ np.asarray(cur_R).T) / rot_scale
    for v in (dp, dr):
        m = np.abs(v).max()
        if m > 1:
            v /= m
    return np.concatenate([dp, dr, [1.0 if grip > 0 else -1.0]])


def disp_bin(m: float | None) -> str:
    if m is None or not np.isfinite(m):
        return "none"
    for lo, hi, name in BINS:
        if m < hi:
            return name
    return "20-30" if m <= MAX_DISP_M + 0.005 else ">30"   # settling may add a few mm past 30 cm


def bin_for_attempt(i: int, want: str | None = None) -> tuple[float, float, str]:
    if want is not None:
        return next(b for b in BINS if b[2] == want)
    return BINS[i % len(BINS)]


def next_bin(kept: dict, i: int) -> str:
    """Oversampling (research 411, Dec 20): the bin with the fewest kept demos so far; ties go round robin from i."""
    names = [b[2] for b in BINS]
    m = min(kept.get(n, 0) for n in names)
    for j in range(len(names)):
        n = names[(i + j) % len(names)]
        if kept.get(n, 0) == m:
            return n
    return names[i % len(names)]


KNOCK_M = 0.03          # knock filter: a non-target object moved more than 3 cm ...
KNOCK_DEG = 30.0        # ... or tilted more than 30 degrees during execution -> rejected


def knocked(before: dict, after: dict, exclude: set) -> tuple[str, float, float] | None:
    """before/after: {object: (xyz, 3x3 R)}. First non-excluded object that moved > KNOCK_M or tilted > KNOCK_DEG
    (angle between its z axes): (name, cm, deg); None if none did."""
    for o in sorted(before):
        if o in exclude or o not in after:
            continue
        (p0, R0), (p1, R1) = before[o], after[o]
        d = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
        cz = float(np.clip(np.asarray(R0)[:, 2] @ np.asarray(R1)[:, 2], -1, 1))
        deg = math.degrees(math.acos(cz))
        if d > KNOCK_M or deg > KNOCK_DEG:
            return o, round(100 * d, 2), round(deg, 1)
    return None


def layout_distance(a: dict, b: dict) -> float:
    """Distance between two layouts {object: [x, y]}: the largest xy distance over the objects both name (m).
    inf when they share no object."""
    common = sorted(set(a) & set(b))
    if not common:
        return float("inf")
    return max(float(np.linalg.norm(np.asarray(a[k][:2], float) - np.asarray(b[k][:2], float))) for k in common)


def nearest_eval(layout: dict, evals: list[dict] | None, task: str | None = None) -> tuple[float | None, int | None]:
    """(distance to the nearest eval layout, its index). An eval entry is {"objects": {name: [x, y]}, "task": opt};
    entries with another task are skipped. (None, None) when no guard list is given."""
    if evals is None:
        return None, None
    best, idx = float("inf"), None
    for i, ev in enumerate(evals):
        if task and ev.get("task") and ev["task"] != task:
            continue
        d = layout_distance(layout, ev["objects"])
        if d < best:
            best, idx = d, i
    return best, idx


def leaks(dist: float | None, guard_m: float = GUARD_M) -> bool:
    return dist is not None and dist < guard_m


def in_reach(p_world, base_pos, base_R=np.eye(3), shoulder_z=SHOULDER_Z, lo=REACH_MIN, hi=REACH_MAX) -> bool:
    """Geometric Panda reach check: the point is in front of the base and between lo and hi from the shoulder."""
    q = (np.asarray(p_world, np.float64) - np.asarray(base_pos)) @ np.asarray(base_R)
    r = float(np.linalg.norm(q - np.array([0.0, 0.0, shoulder_z])))
    return bool(q[0] > 0.0 and lo <= r <= hi)


def support_groups(movable: list[str], z: dict, touching: set[tuple[str, str]], table: str = "table") -> dict:
    """{object: group root or None}. Objects touching the table are roots; an object touching a lower movable
    object rides on it (same root); anything else (on a fixture, in a drawer) stays put (None)."""
    parent = {}
    for o in movable:
        if (o, table) in touching or (table, o) in touching:
            parent[o] = o
            continue
        under = [p for p in movable if p != o and ((o, p) in touching or (p, o) in touching) and z[p] < z[o]]
        parent[o] = min(under, key=lambda p: z[p]) if under else None
    def find(o):
        seen = set()
        while o is not None and o not in seen:
            if parent[o] == o:
                return o
            seen.add(o)
            o = parent[o]
        return None          # rests on a fixture somewhere down the stack, or a cycle
    return {o: find(o) for o in movable}


def new_collisions(now: set[tuple[str, str]], before: set[tuple[str, str]], ignore=("table",)) -> list[tuple[str, str]]:
    """Penetrating owner pairs present now but not in the source state (order-free), table contacts ignored."""
    norm = lambda s: {tuple(sorted(p)) for p in s}   # noqa: E731
    return sorted(p for p in norm(now) - norm(before) if not (set(p) & set(ignore)) and p[0] != p[1])


def sample_offsets(roots: list[str], key_root: str | None, attempt: int, rng: np.random.Generator,
                   want: str | None = None) -> dict:
    """{group root: [dx, dy]}: the key root's radius inside the attempt's bin, others uniform in [0, 30] cm."""
    out = {}
    lo, hi, _ = bin_for_attempt(attempt, want)
    for r in roots:
        rad = rng.uniform(lo, hi) if r == key_root else rng.uniform(0.0, MAX_DISP_M)
        ang = rng.uniform(0, 2 * math.pi)
        out[r] = [rad * math.cos(ang), rad * math.sin(ang)]
    return out


def layout_seed(base_seed: int, task: str, attempt: int) -> int:
    return int(np.random.SeedSequence([base_seed, zlib.crc32(task.encode()), attempt]).generate_state(1)[0])


def owner_of(name: str, objects: list[str], fixtures: list[str]) -> str:
    """Body name -> what it belongs to: an object or fixture name, 'robot', 'table', 'world' or the body itself."""
    if name in ("world", ""):
        return "world"
    if name.startswith(("robot0_", "gripper0_", "mount0_")):
        return "robot"
    for o in sorted(list(objects) + list(fixtures), key=len, reverse=True):
        if name == o or name.startswith(o + "_"):
            return "table" if _is_support(o) else o
    return "table" if _is_support(name) else name


def _is_support(name: str) -> bool:
    """The scene's resting surface: the table (spatial, goal) or the floor (libero_object's floor scenes)."""
    return "table" in name or "floor" in name


def task_kind(goal: list) -> str:
    """'pick_place' when every goal predicate is On/In, 'articulated' when none is, else 'mixed'."""
    pp = [str(g[0]).lower() in ("on", "in") for g in goal]
    return "pick_place" if all(pp) else ("articulated" if not any(pp) else "mixed")


def yield_table(rows: list[dict]) -> dict:
    """{task: {bin: [kept, attempts]}} plus an 'all' bin, over attempted rows (task-level skips left out)."""
    out: dict = {}
    for r in rows:
        if r.get("attempt") is None:
            continue
        t = out.setdefault(r["task"], {})
        for b in (r["disp_bin"], "all"):
            c = t.setdefault(b, [0, 0])
            c[0] += int(bool(r["kept"]))
            c[1] += 1
    return out


def grid(frames: list[np.ndarray], cols: int = 4) -> np.ndarray:
    """Contact sheet: equal-size HxWx3 frames in rows of `cols` (blank tiles fill the last row)."""
    h, w = frames[0].shape[:2]
    rows = math.ceil(len(frames) / cols)
    out = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = f
    return out


def pick_frames(n: int, k: int = 8) -> list[int]:
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, min(k, n))}) if n else []


# ================================================================ hdf5 (h5py only)
def write_demo(f, key: str, rec: dict, attrs: dict) -> None:
    """One demo in LIBERO's hdf5 layout (policy/libero/sim.py docstring) under f['data'][key]."""
    g = f.require_group("data").create_group(key)
    g.create_dataset("actions", data=np.asarray(rec["actions"], np.float64))
    g.create_dataset("states", data=np.asarray(rec["states"], np.float64))
    n = len(rec["actions"])
    g.create_dataset("rewards", data=np.zeros(n, np.uint8))
    d = np.zeros(n, np.uint8)
    d[-1] = 1
    g.create_dataset("dones", data=d)
    o = g.create_group("obs")
    for k in ("ee_states", "gripper_states", "joint_states", "ee_pos", "ee_ori"):
        if k in rec:
            o.create_dataset(k, data=np.asarray(rec[k], np.float64))
    for k in ("agentview_rgb", "eye_in_hand_rgb"):
        if k in rec:
            o.create_dataset(k, data=np.asarray(rec[k], np.uint8), compression="gzip", compression_opts=4)
    g.attrs["num_samples"] = n
    for k, v in attrs.items():
        g.attrs[k] = v if isinstance(v, (str, int, float, np.ndarray)) else json.dumps(v)


# ================================================================ simulator side (LIBERO env, imports lazy)
def resolve(spec: str) -> dict:
    """'libero_spatial/0' or 'libero_goal/put_the_bowl_on_the_plate' -> task_info + 'key' (suite/name)."""
    from policy.libero import sim
    suite, rest = spec.split("/", 1)
    if rest.isdigit():
        info = sim.task_info(suite, int(rest))
    else:
        s = sim.get_suite(suite)
        ids = [i for i in range(s.n_tasks) if s.get_task(i).name == rest]
        if not ids:
            raise KeyError(f"no task {rest} in {suite}")
        info = sim.task_info(suite, ids[0])
    info["key"] = f"{suite}/{info['name']}"
    return info


def _names(e) -> list[str]:
    m = e.sim.model
    return [m.body(i).name for i in range(m.nbody)]


def free_joints(e) -> dict:
    """{object: (qpos adr, dof adr)} for objects with a free joint (the movable ones)."""
    m = e.sim.model
    names = _names(e)
    objs = list(e.objects_dict)
    out = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) != 0:          # mjJNT_FREE
            continue
        own = owner_of(names[int(m.jnt_bodyid[j])], objs, list(getattr(e, "fixtures_dict", {})))
        if own in objs and own not in out:
            out[own] = (int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))
    return out


def touching(e, owners: list[str], pen: float | None = None) -> set[tuple[str, str]]:
    """Owner pairs in contact (pen: only contacts deeper than pen metres)."""
    m, d = e.sim.model, e.sim.data
    e.sim.forward()          # contacts are only filled by a forward pass (a state reset alone leaves ncon stale or 0)
    out = set()
    for c in d.contact[:d.ncon]:
        if pen is not None and c.dist > -pen:
            continue
        a, b = owners[int(m.geom_bodyid[c.geom1])], owners[int(m.geom_bodyid[c.geom2])]
        if a != b:
            out.add((a, b))
    return out


def settled_touching(env, owners: list[str], n: int = 5) -> set[tuple[str, str]]:
    """Owner pairs in contact after n no-op steps, then the state is restored. LIBERO's saved start states leave
    resting objects a hair above their support (ncon 0 at reset), so contacts read at reset show nothing."""
    from policy.libero import sim
    e = env.env
    st = e.sim.get_state()
    for _ in range(n):
        env.step(sim.NOOP)
    tp = touching(e, owners)
    e.sim.set_state(st)
    e.sim.forward()
    return tp


def obj_pose(e, name: str) -> np.ndarray:
    i = e.obj_body_id[name]
    return pose(e.sim.data.body_xpos[i], np.asarray(e.sim.data.body_xmat[i]).reshape(3, 3))


def place_frame(env, spec: dict) -> np.ndarray:
    """The place target's pose: the BDDL region site when there is one, else its object's body."""
    from policy.libero.points import body_name
    e = env.env
    m = e.sim.model
    sites = [m.site(i).name for i in range(m.nsite)]
    if spec["place"] in sites:
        i = sites.index(spec["place"])
        return pose(e.sim.data.site_xpos[i], np.asarray(e.sim.data.site_xmat[i]).reshape(3, 3))
    return obj_pose(e, body_name(env, spec["place"]))


def eef(e) -> tuple[np.ndarray, np.ndarray]:
    i = e.sim.model.site_name2id("gripper0_grip_site")
    return np.array(e.sim.data.site_xpos[i]), np.array(e.sim.data.site_xmat[i]).reshape(3, 3)


def controller_scales(e) -> tuple[float, float]:
    """(pos, rot) action scale from the live OSC controller, else robosuite's defaults."""
    try:
        c = e.robots[0].controller
        hi, lo = np.asarray(c.output_max, float), np.asarray(c.output_min, float)
        ih, il = np.asarray(c.input_max, float), np.asarray(c.input_min, float)
        s = (hi - lo) / (ih - il) * np.ones(6)
        return float(s[0]), float(s[3])
    except Exception:
        return POS_SCALE, ROT_SCALE


class _Demo:
    """Enough of an h5py demo group for sim.reset_to_demo: attrs['model_file'] and ['states'][0]."""

    def __init__(self, model_file: str, state: np.ndarray):
        self.attrs = {"model_file": model_file}
        self._s = {"states": np.asarray(state)[None]}

    def __getitem__(self, k):
        return self._s[k]


def source_trace(env, demo) -> dict:
    """Replay a source demo's stored states: prims' contact / target trace plus eef rotations, the grasp object's
    and the place target's poses, and the controller target pose of every step."""
    from policy.libero import prims as P
    from policy.libero.points import body_name
    tr = P.trace_demo(env, demo, pm=False)
    spec = json.loads(tr["spec"])
    e = env.env
    states, acts = demo["states"][()], demo["actions"][()]
    L = P.lift_frame(tr)
    pos, rot = np.zeros((len(states), 3)), np.zeros((len(states), 3, 3))
    grasp = body_name(env, spec["target"])
    for t, s in enumerate(states):
        e.sim.set_state_from_flattened(s)
        e.sim.forward()
        pos[t], rot[t] = eef(e)
        if t == 0:
            f_obj = obj_pose(e, grasp)
        if L is not None and t == L:
            f_place = place_frame(env, spec)
    first = int(np.argmax(tr["contact_target"])) if tr["contact_target"].any() else None
    ps, rs = controller_scales(e)
    return {"spec": spec, "grasp": grasp, "lift": L, "first_touch": first, "n": len(states),
            "targets": source_targets(pos, rot, acts, ps, rs), "grip": acts[:, 6].copy(),
            "frame_obj": f_obj, "frame_place": f_place if L is not None else None, "scales": (ps, rs)}


def shift_xy(e, joints: dict, name: str, dxy) -> None:
    """Move an object's free joint by dxy (m) in world x, y; velocities zeroed."""
    qa, da = joints[name]
    e.sim.data.qpos[qa:qa + 2] += np.asarray(dxy, np.float64)
    e.sim.data.qvel[da:da + 6] = 0.0


def _frame(obs, key="agentview_image") -> np.ndarray:
    from policy.libero import sim
    return sim.upright(obs[key], None)


def _render(e) -> np.ndarray:
    from policy.libero import sim
    img = e.sim.render(camera_name="agentview", width=sim.RAW_SIZE, height=sim.RAW_SIZE)
    return np.ascontiguousarray(np.asarray(img)[::-1])


def run_attempt(env, task: str, demo_file, src_keys: list[str], traces: dict, attempt: int, base_seed: int,
                evals: list[dict] | None, max_steps: int = MAX_PLAN_STEPS, want: str | None = None,
                guard_sources: str = "all") -> tuple[dict, dict | None, list]:
    """One layout + transfer. Returns (JSONL row, recorded demo or None, frames for a contact sheet)."""
    from policy.libero import sim
    e = env.env
    seed = layout_seed(base_seed, task, attempt)
    rng = np.random.default_rng(seed)
    want = bin_for_attempt(attempt, want)[2]
    row = {"task": task, "attempt": attempt, "layout_seed": seed, "bin_wanted": want, "kept": False,
           "reason": None, "source_demo": None, "displacement_cm": {}, "disp_bin": "none", "bin_object": None,
           "nearest_eval_cm": None, "guard": "no guard list" if evals is None else f"{len(evals)} eval layouts"}
    frames: list = []
    # 1. source demo with a lift (up to 5 draws)
    tr = None
    for _ in range(5):
        k = src_keys[int(rng.integers(len(src_keys)))]
        if k not in traces:
            traces[k] = source_trace(env, demo_file["data"][k])
        if traces[k]["lift"] is not None and traces[k]["lift"] >= 1:
            tr = traces[k]
            break
    row["source_demo"] = k
    if tr is None:
        row["reason"] = "no_lift_in_source"
        return row, None, frames
    src = demo_file["data"][k]
    sim.reset_to_demo(env, src)
    names = _names(e)
    objs, fixt = list(e.objects_dict), list(getattr(e, "fixtures_dict", {}))
    owners = [owner_of(n, objs, fixt) for n in names]
    joints = free_joints(e)
    movable = sorted(joints)
    z0 = {o: float(e.sim.data.body_xpos[e.obj_body_id[o]][2]) for o in movable}
    xy0 = {o: np.array(e.sim.data.body_xpos[e.obj_body_id[o]][:2]) for o in movable}
    R0 = {o: np.asarray(e.sim.data.body_xmat[e.obj_body_id[o]]).reshape(3, 3) for o in movable}
    roots = support_groups(movable, z0, settled_touching(env, owners))
    pen0 = touching(e, owners, PEN_M)
    groups = sorted({r for r in roots.values() if r is not None})
    key_root = roots.get(tr["grasp"])
    if key_root is None:        # the grasp object rests on a fixture: bin the place object instead
        from policy.libero.points import body_name
        try:
            key_root = roots.get(body_name(env, tr["spec"]["place"]))
        except KeyError:
            key_root = None
    row["fixed_objects"] = [o for o in movable if roots[o] is None]
    # 2. move, collision check (redraw the layout up to MAX_DRAWS times: rejection sampling of a collision-free
    #    layout inside the attempt's bin, no physics stepped), then settle
    st0 = e.sim.get_state()
    for draw in range(1, MAX_DRAWS + 1):
        off = sample_offsets(groups, key_root, attempt, rng, want)
        for o in movable:
            if roots[o] is not None:
                shift_xy(e, joints, o, off[roots[o]])
        e.sim.forward()
        coll = new_collisions(touching(e, owners, PEN_M), pen0)
        if not coll:
            break
        e.sim.set_state(st0)
        e.sim.forward()
    row["draws"] = draw
    row["offsets_cm"] = {r: np.round(np.asarray(v) * 100, 2).tolist() for r, v in off.items()}
    if coll:
        row["reason"] = "collision"
        row["collisions"] = [list(p) for p in coll[:5]]
        return row, None, [_render(e)]
    for _ in range(SETTLE):
        obs, *_ = env.step(sim.NOOP)
    xy, disp = {}, {}
    for o in movable:
        i = e.obj_body_id[o]
        p = np.array(e.sim.data.body_xpos[i])
        Rn = np.asarray(e.sim.data.body_xmat[i]).reshape(3, 3)
        xy[o] = p[:2].round(4).tolist()
        disp[o] = float(np.linalg.norm(p[:2] - xy0[o]))
        moved_to = xy0[o] + (np.asarray(off[roots[o]]) if roots[o] else 0.0)
        if row["reason"] is None:
            if p[2] < z0[o] - FALL_M:
                row["reason"] = "off_table"
            elif math.degrees(rot_angle(Rn @ R0[o].T)) > TIP_DEG:
                row["reason"] = "tipped"
            elif np.linalg.norm(p[:2] - moved_to) > SLIDE_M:
                row["reason"] = "unstable"
        if row["reason"]:
            row["bad_object"] = row.get("bad_object", o)
    row["layout_xy"] = xy
    row["displacement_cm"] = {o: round(100 * v, 2) for o, v in disp.items()}
    bo = tr["grasp"] if roots.get(tr["grasp"]) else key_root
    if bo is not None:
        row["bin_object"] = bo
        row["disp_bin"] = disp_bin(disp[bo])
        row["bin_disp_cm"] = round(100 * disp[bo], 2)
    if row["reason"]:
        return row, None, [_frame(obs)]
    # guard, logged per source (research Dec 20: standard init states vs LIBERO-PRO swap states); --guard-sources
    # swap guards against the swap states only
    d_by = {}
    if evals is not None:
        for src_name, sel in (("standard", lambda ev: not str(ev.get("source", "")).endswith("_swap")),
                              ("swap", lambda ev: str(ev.get("source", "")).endswith("_swap"))):
            d_s, _ = nearest_eval(xy, [ev for ev in evals if sel(ev)], task)
            d_by[src_name] = d_s
            row[f"nearest_{src_name}_cm"] = round(100 * d_s, 2) if d_s is not None and np.isfinite(d_s) else None
    d_ev, i_ev = nearest_eval(xy, evals, task)
    if d_ev is not None:
        row["nearest_eval_cm"] = round(100 * d_ev, 2) if np.isfinite(d_ev) else None
        row["nearest_eval_idx"] = i_ev
    row["guard_hits"] = [k for k, v in d_by.items() if leaks(v)]
    if (leaks(d_by.get("swap")) if guard_sources == "swap" else leaks(d_ev)):
        row["reason"] = "leakage_guard"
        return row, None, [_frame(obs)]
    # 3. reach check at the pre-grasp and place poses
    from policy.libero import prims as P
    base_p, base_R = P.base_pose(env)
    f_obj_new = obj_pose(e, tr["grasp"])
    f_place_new = place_frame(env, tr["spec"])
    pick = transfer(tr["targets"][:tr["lift"]], tr["frame_obj"], f_obj_new)
    place = transfer(tr["targets"][tr["lift"]:], tr["frame_place"], f_place_new)
    pre = max(0, (tr["first_touch"] or tr["lift"]) - PREGRASP_BEFORE)
    if not in_reach(pick[min(pre, len(pick) - 1), :3, 3], base_p, base_R):
        row["reason"] = "unreachable_pregrasp"
        return row, None, [_frame(obs)]
    if not in_reach(place[-1, :3, 3], base_p, base_R):
        row["reason"] = "unreachable_place"
        return row, None, [_frame(obs)]
    # 4. restart from the settled state the way the replay test does, then execute
    s0 = env.get_sim_state()
    obs = sim.reset_to_demo(env, _Demo(src.attrs["model_file"], s0))

    def poses_now() -> dict:
        return {o: (np.array(e.sim.data.body_xpos[e.obj_body_id[o]]),
                    np.asarray(e.sim.data.body_xmat[e.obj_body_id[o]]).reshape(3, 3).copy()) for o in movable}
    before = poses_now()
    tgt_roots = {roots.get(tr["grasp"]), key_root} - {None}
    try:
        from policy.libero.points import body_name
        place_obj = body_name(env, tr["spec"]["place"])
    except Exception:
        place_obj = None
    exclude = {tr["grasp"], place_obj} | {o for o in movable if roots.get(o) in tgt_roots}
    ps, rs = tr["scales"]
    rec = {k: [] for k in ("actions", "states", "agentview_rgb", "eye_in_hand_rgb", "ee_states", "gripper_states",
                           "joint_states", "ee_pos", "ee_ori")}
    first = -1
    t_exec = time.time()

    def go(targets, grips) -> bool:
        nonlocal obs, first
        for T, g in zip(targets, grips):
            if len(rec["actions"]) >= max_steps:
                return False
            p, R = eef(e)
            a = pose_to_action(p, R, T, g, ps, rs)
            rec["states"].append(env.get_sim_state())
            obs, *_ = env.step(a)
            rec["actions"].append(a)
            rec["agentview_rgb"].append(np.asarray(obs["agentview_image"]))
            rec["eye_in_hand_rgb"].append(np.asarray(obs["robot0_eye_in_hand_image"]))
            aa = sim.quat2axisangle(obs["robot0_eef_quat"])
            rec["ee_states"].append(np.concatenate([obs["robot0_eef_pos"], aa]))
            rec["ee_pos"].append(np.asarray(obs["robot0_eef_pos"]))
            rec["ee_ori"].append(aa)
            rec["gripper_states"].append(np.asarray(obs["robot0_gripper_qpos"])[:2])
            rec["joint_states"].append(np.asarray(obs["robot0_joint_pos"]))
            if env.check_success():
                first = len(rec["actions"]) - 1
                return False
        return True

    lift = tr["lift"]
    stages = [("pick", pick, tr["grip"][:lift]), ("place", place, tr["grip"][lift:])]
    for name, poses, grips in stages:
        p, R = eef(e)
        cur = pose(p, R)
        n_i = interp_steps(cur, poses[0])
        ok = go(interpolate(cur, poses[0], n_i), [grips[0]] * n_i) and go(poses, grips)
        row[f"interp_{name}"] = n_i
        if not ok:
            break
    row["steps"] = len(rec["actions"])
    row["exec_s"] = round(time.time() - t_exec, 1)
    frames = [_frame({"agentview_image": rec["agentview_rgb"][i]}) for i in pick_frames(len(rec["actions"]))]
    if first < 0:
        row["reason"] = "too_long" if len(rec["actions"]) >= max_steps else "goal_not_met"
        row["_video"] = rec["agentview_rgb"]          # popped before the row is written (reject videos, Dec 20)
        return row, None, frames
    kn = knocked(before, poses_now(), exclude)
    if kn is not None:
        row["reason"] = "knock"
        row["knock"] = list(kn)
        row["_video"] = rec["agentview_rgb"]
        return row, None, frames
    row["kept"], row["reason"], row["success_step"] = True, "kept", first
    rec["model_file"] = src.attrs["model_file"]
    return row, rec, frames


def _commit() -> str:
    """The code commit (policy.paths.code_commit: RUA_CODE_COMMIT, else the COMMIT file rsync writes, else git)."""
    from policy import paths
    return paths.code_commit()


def _slug(task: str) -> str:
    return task.replace("/", "__")


def load_evals(path: str | None) -> list[dict] | None:
    """Eval layouts JSON: [{"task": "libero_spatial/<name>" (optional), "objects": {"<obj>_1": [x, y], ...}}, ...]
    (world xy in metres, object names as in the BDDL)."""
    if not path:
        return None
    ev = json.loads(Path(path).read_text())
    return ev["layouts"] if isinstance(ev, dict) else ev


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def cmd_generate(a) -> None:
    import h5py
    from policy.libero import prims as P
    from policy.libero import sim
    out = Path(a.out)
    evals = load_evals(a.eval_layouts)
    commit = _commit()
    print(f"R1 generator | data | guard: {'no guard list' if evals is None else f'{len(evals)} eval layouts'} "
          f"| commit {commit}", flush=True)
    for spec_ in a.tasks:
        info = resolve(spec_)
        task = info["key"]
        jl = out / "attempts" / f"{_slug(task)}.jsonl"
        jl.parent.mkdir(parents=True, exist_ok=True)
        done = {r["attempt"]: r for r in _rows(jl) if r.get("attempt") is not None}
        env = sim.make_env(info["bddl"], size=sim.RAW_SIZE, render=True)
        sim.reset_to_state(env, info["init_states"][0])
        goal = env.env.parsed_problem["goal_state"]
        kind = task_kind(goal)
        if kind != "pick_place":
            if any(r.get("attempt") is None for r in _rows(jl)):
                env.close()
                continue
            with jl.open("a") as fh:
                fh.write(json.dumps({"task": task, "attempt": None, "kept": False, "reason": f"skipped_{kind}",
                                     "goal": [list(g) for g in goal], "commit": commit}) + "\n")
            print(f"== {task}: {kind} goal {goal}, skipped (round 1 moves pick-place tasks only)", flush=True)
            env.close()
            continue
        P.goal_spec(env)
        hp = out / f"{task}_demo.hdf5"
        hp.parent.mkdir(parents=True, exist_ok=True)
        sheets = out / "sheets" / _slug(task)
        sheets.mkdir(parents=True, exist_ok=True)
        n_sheet = {"kept": len(list(sheets.glob("kept_*.png"))), "rejected": len(list(sheets.glob("rejected_*.png")))}
        traces: dict = {}
        with h5py.File(info["demo"], "r") as src, h5py.File(hp, "a") as dst:
            if "data" not in dst:
                g = dst.create_group("data")
                for k, v in src["data"].attrs.items():
                    g.attrs[k] = v
                g.attrs["generator"] = "policy/libero/gen_demos.py"
                g.attrs["generator_commit"] = commit
                g.attrs["source_file"] = str(info["demo"])
            keys = sim.demo_keys(src)
            # --kept-target N (research Dec 20): equal thirds of kept demos across the bins, each attempt aimed at the
            # bin with the fewest kept so far; stop at N kept or 5 N attempts. Without it: --attempts, round robin.
            kept_bins: dict = {}
            for r in done.values():
                if r.get("kept"):
                    kept_bins[r.get("bin_wanted")] = kept_bins.get(r.get("bin_wanted"), 0) + 1
            n_try = (5 * a.kept_target) if a.kept_target else a.attempts
            n_vid = len(list(sheets.glob("rejected_*.mp4")))
            for i in range(a.start, a.start + n_try):
                if a.kept_target and sum(kept_bins.values()) >= a.kept_target:
                    break
                if i in done:
                    continue
                t0 = time.time()
                want = next_bin(kept_bins, i) if a.kept_target else None
                try:
                    row, rec, frames = run_attempt(env, task, src, keys, traces, i, a.seed, evals, want=want,
                                                   guard_sources=a.guard_sources)
                except Exception as ex:      # a crash in one layout must not end the job; logged with its reason
                    row, rec, frames = ({"task": task, "attempt": i, "layout_seed": layout_seed(a.seed, task, i),
                                         "kept": False, "reason": f"exception: {type(ex).__name__}: {ex}"[:300],
                                         "disp_bin": "none", "displacement_cm": {}}, None, [])
                row["seconds"] = round(time.time() - t0, 1)
                row["commit"] = commit
                video = row.pop("_video", None)
                if row.get("kept"):
                    kept_bins[row["bin_wanted"]] = kept_bins.get(row["bin_wanted"], 0) + 1
                if video is not None and n_vid < SHEETS_PER_KIND:     # executed rejects (goal_not_met, knock)
                    try:
                        import imageio
                        imageio.mimwrite(sheets / f"rejected_{i:04d}_{row['reason']}.mp4",
                                         [sim.upright(x, None) for x in video], fps=20)
                        n_vid += 1
                    except Exception as ex:
                        print("  (no reject mp4:", type(ex).__name__, ex, ")", flush=True)
                if rec is not None:
                    key = f"demo_{i}"
                    if key in dst["data"]:     # a partial write from a killed run of this same attempt
                        del dst["data"][key]
                    write_demo(dst, key, rec, {"model_file": rec.pop("model_file"), "source_demo": row["source_demo"],
                                               "layout_seed": row["layout_seed"], "attempt": i,
                                               "displacement_cm": row["displacement_cm"],
                                               "layout_xy": row.get("layout_xy", {})})
                    dst.flush()
                    row["demo_key"] = key
                kind_ = "kept" if row["kept"] else "rejected"
                if frames and n_sheet[kind_] < SHEETS_PER_KIND:
                    import imageio
                    imageio.imwrite(sheets / f"{kind_}_{i:04d}_{str(row['reason']).split(':')[0]}.png", grid(frames))
                    n_sheet[kind_] += 1
                    if rec is not None:
                        try:
                            imageio.mimwrite(sheets / f"{kind_}_{i:04d}.mp4",
                                             [sim.upright(x, None) for x in dst["data"][row["demo_key"]]["obs/agentview_rgb"][()]],
                                             fps=20)
                        except Exception as ex:
                            print("  (no mp4:", type(ex).__name__, ex, ")", flush=True)
                with jl.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"{task} attempt {i} src {row.get('source_demo')} bin {row['disp_bin']} "
                      f"-> {row['reason']} ({row['seconds']} s)", flush=True)
        env.close()
    print_summary(out)


def print_summary(out: Path) -> dict:
    rows = [r for p in sorted((Path(out) / "attempts").glob("*.jsonl")) for r in _rows(p)]
    tab = yield_table(rows)
    for task, bins in tab.items():
        cells = "  ".join(f"{b}: {bins[b][0]}/{bins[b][1]}" for b in ("0-10", "10-20", "20-30", ">30", "none", "all")
                          if b in bins)
        print(f"YIELD {task}  {cells}")
        reasons: dict = {}
        for r in rows:
            if r["task"] == task and r.get("attempt") is not None:
                k = str(r["reason"]).split(":")[0]
                reasons[k] = reasons.get(k, 0) + 1
        print("      reasons", reasons)
    for r in rows:
        if r.get("attempt") is None:
            print(f"SKIPPED {r['task']}: {r['reason']}")
    return tab


def cmd_summary(a) -> None:
    print_summary(Path(a.dir))


def bddl_for(task: str) -> str:
    import os
    from libero.libero import get_libero_path
    suite, name = task.split("/")
    return os.path.join(get_libero_path("bddl_files"), suite, name + ".bddl")


def cmd_replay(a) -> None:
    """Replay test of kept demos in a fresh env (no cameras): recorded actions must reach success again."""
    import csv
    import h5py
    from policy.libero import sim
    from policy.libero.replay_test import replay
    root = Path(a.dir)
    files = sorted(p for p in root.glob("*/*_demo.hdf5") if p.parent.name.startswith("libero"))
    rows, lines = [], []
    for p in files:
        task = f"{p.parent.name}/{p.name[:-len('_demo.hdf5')]}"
        if a.tasks and task not in a.tasks:
            continue
        env = sim.make_env(bddl_for(task), render=False)
        with h5py.File(p, "r") as f:
            keys = sim.demo_keys(f)[:a.n] if "data" in f else []
            for k in keys:
                r = {"task": task, "demo": k, **replay(env, f["data"][k])}
                rows.append(r)
                print(r, flush=True)
        env.close()
        ok = sum(r["success"] for r in rows if r["task"] == task)
        lines.append((ok, len(keys), f"REPLAY {task}: {ok}/{len(keys)} kept demos succeed again in a fresh env"))
        print(lines[-1][2], flush=True)
    print("\n".join(x[2] for x in lines))
    passed = bool(lines) and all(n and ok >= 0.9 * n for ok, n, _ in lines)
    print("GEN REPLAY TEST", "PASS" if passed else "FAIL", "(need >= 90% per task, e.g. 9/10)")
    commit = _commit()
    for task in sorted({r["task"] for r in rows}):      # one CSV per task: array jobs replay in parallel
        mine = [{**r, "commit": commit} for r in rows if r["task"] == task]
        (root / "replay").mkdir(exist_ok=True)
        with open(root / "replay" / f"{_slug(task)}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(mine[0]))
            w.writeheader()
            w.writerows(mine)


def cmd_classify(a) -> None:
    """Which tasks count as pick-place: every BDDL goal predicate On/In (task_kind), and the grasp object's
    support (table, a movable object, or a fixture: then it is not moved and the place object sets the bin)."""
    from policy.libero import prims as P
    from policy.libero import sim
    for suite in a.suites:
        for tid in range(sim.n_tasks(suite)):
            info = sim.task_info(suite, tid)
            env = sim.make_env(info["bddl"], size=sim.RAW_SIZE, render=False)
            sim.reset_to_state(env, info["init_states"][0])
            e = env.env
            goal = e.parsed_problem["goal_state"]
            kind = task_kind(goal)
            extra = {}
            if kind == "pick_place":
                spec = P.goal_spec(env)
                from policy.libero.points import body_name
                names = _names(e)
                owners = [owner_of(n, list(e.objects_dict), list(getattr(e, "fixtures_dict", {}))) for n in names]
                mov = sorted(free_joints(e))
                z = {o: float(e.sim.data.body_xpos[e.obj_body_id[o]][2]) for o in mov}
                tp = settled_touching(env, owners)
                roots = support_groups(mov, z, tp)
                g = body_name(env, spec["target"])
                extra = {"ncon": int(e.sim.data.ncon), "touch_sample": sorted(tp)[:8]}
                extra.update({"grasp": g, "grasp_moves": roots.get(g) is not None, "movable": mov,
                         "fixed": [o for o in mov if roots[o] is None]})
            print(json.dumps({"task": f"{suite}/{info['name']}", "id": tid, "kind": kind,
                              "goal": [list(x) for x in goal], **extra}), flush=True)
            env.close()


def cmd_merge(a) -> None:
    """Human demos then generated ones into <out>/<suite>/<task>_demo.hdf5, keys renumbered demo_0.., each
    demo's attrs['origin'] = 'human' | 'generated'. Inputs are only read."""
    import h5py
    from policy.libero import sim
    from policy.libero.data import demo_path
    for task in a.tasks:
        dst_p = Path(a.out) / f"{task}_demo.hdf5"
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        if dst_p.exists():
            raise FileExistsError(dst_p)
        with h5py.File(dst_p, "w") as dst:
            n = 0
            for origin, p in (("human", demo_path(task, Path(a.human_root) if a.human_root else None)),
                              ("generated", Path(a.gen) / f"{task}_demo.hdf5")):
                with h5py.File(p, "r") as src:
                    if "data" not in dst:
                        g = dst.create_group("data")
                        for k, v in src["data"].attrs.items():
                            g.attrs[k] = v
                    for k in sim.demo_keys(src):
                        src.copy(src["data"][k], dst["data"], name=f"demo_{n}")
                        dst["data"][f"demo_{n}"].attrs["origin"] = origin
                        dst["data"][f"demo_{n}"].attrs["origin_key"] = k
                        n += 1
            print(f"MERGE {task}: {n} demos -> {dst_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("generate")
    p.add_argument("--tasks", nargs="+", required=True, help="suite/<id> or suite/<task name>")
    p.add_argument("--attempts", type=int, default=20)
    p.add_argument("--start", type=int, default=0, help="first attempt index (attempts already logged are skipped)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-layouts", default=None, help="JSON list of eval layouts for the leakage guard")
    p.add_argument("--guard-sources", default="all", choices=["all", "swap"],
                   help="all: standard init states and LIBERO-PRO swap states; swap: swap states only")
    p.add_argument("--kept-target", type=int, default=0,
                   help="kept demos per task, equal thirds per bin, at most 5x attempts (replaces --attempts)")
    p = sub.add_parser("replay")
    p.add_argument("--dir", required=True)
    p.add_argument("--n", type=int, default=10, help="kept demos per task")
    p.add_argument("--tasks", nargs="*", default=None)
    p = sub.add_parser("summary")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("classify")
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal"])
    p = sub.add_parser("merge")
    p.add_argument("--tasks", nargs="+", required=True, help="suite/<task name>")
    p.add_argument("--gen", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--human-root", default=None, help="default $LIBERO_DATA")
    a = ap.parse_args()
    {"generate": cmd_generate, "replay": cmd_replay, "summary": cmd_summary, "classify": cmd_classify,
     "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
