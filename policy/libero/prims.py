"""LIBERO primitives (Adi, Dec 2, relaying Xiatao: "debug on LIBERO, run at scale on RoboCasa").

Port of policy/primitives.py (RoboCasa) to LIBERO demos, plus the depth point maps the 3D command needs
(LIBERO demos store RGB only). One CPU pass per demo replays the stored MuJoCo states and writes:
  contact_target [T]          gripper bodies touch the task's target bodies
  target_pos [T, 3]           target position (the grasped object, or the fixture part: stove button, drawer)
  place_pos [3] | NaN         where the object goes (the BDDL goal region's site, at frame 0)
  eef [T, 3]                  end-effector position (world)
  pm [T, K, 3, S, S] float16  point maps (xyz in the robot base frame, NaN = background) per camera
Then `segment` cuts the demo into primitives with RoboCasa's rules on LIBERO's event streams:
  gripper command action[:, 6] > 0 (closes); fingers obs/gripper_states; contacts from the replay.

Targets from the BDDL goal (first predicate):
  (On|In obj region)      pick-place: target = obj body; place = region site (else its parent body); move carry
  (Turnon|Turnoff fixture) target = the fixture's button body;                                    move turn
  (Close|Open region)      target = the drawer body of that region (white_cabinet_1_bottom_region ->
                           white_cabinet_1_cabinet_bottom);                                       move push|pull
Frames: LIBERO's robot base is fixed; points are world minus the base position, rotated by the base
orientation (identity in every LIBERO scene checked), so values sit in the RoboCasa base-frame range.

    python -m policy.libero.prims trace --tasks libero_90/KITCHEN_SCENE3_turn_on_the_stove --out DIR
    python -m policy.libero.prims segment --tasks ... --out DIR
    python -m policy.libero.prims trace|segment --data-root GEN_DIR --tasks ... --out DIR   # generated demos
    (--data-root: the folder with <suite>/<task>_demo.hdf5, default $LIBERO_DATA; episode i = i-th demo key)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy.libero import sim

PM_SIZE = 128            # point maps at the demos' native 128 px (DEM inputs are resized to 256)
GAP, SETTLE_MAX = 5, 15  # as policy/primitives.py
PRE_OVERLAP = 8          # training: each primitive also sees the last 8 frames of the previous one (hand-off states)
MOVE = {"on": "carry", "in": "carry", "turnon": "turn", "turnoff": "turn", "close": "push", "open": "pull"}


# ---------------------------------------------------------------- task spec from the BDDL goal
def goal_spec(env) -> dict:
    """{'pred', 'target', 'place', 'move'} from the first goal predicate of a LIBERO env."""
    e = getattr(env, "env", env)
    g = e.parsed_problem["goal_state"][0]
    pred = g[0].lower()
    if pred not in MOVE:
        raise ValueError(f"unsupported goal {g}")
    return {"pred": pred, "target": g[1], "place": g[2] if len(g) > 2 else None, "move": MOVE[pred],
            "goal": [list(x) for x in e.parsed_problem["goal_state"]]}


def _body_names(e) -> list[str]:
    m = e.sim.model
    return [m.body(i).name for i in range(m.nbody)]


def target_bodies(env, spec: dict) -> tuple[set[int], int]:
    """(body ids whose contact with the gripper counts, the body whose position is the target point)."""
    e = getattr(env, "env", env)
    names = _body_names(e)
    t = spec["target"]
    if spec["pred"] in ("on", "in"):
        from policy.libero.points import body_name
        root = body_name(env, t)
        pre = root + "_"
    elif spec["pred"] in ("turnon", "turnoff"):
        pre = t + "_button"
    else:                       # close / open: 'white_cabinet_1_bottom_region' -> 'white_cabinet_1_cabinet_bottom'
        obj = t.rsplit("_", 2)[0]
        level = t.rsplit("_", 2)[1]
        pre = f"{obj}_cabinet_{level}"
    ids = {i for i, n in enumerate(names) if n == pre.rstrip("_") or n.startswith(pre)}
    if not ids:
        raise LookupError(f"no bodies for target {t} (prefix {pre})")
    main = min(ids)
    if spec["pred"] in ("on", "in"):
        main = e.obj_body_id[body_name(env, t)]
    return ids, main


def place_point(env, spec: dict) -> np.ndarray | None:
    if spec["place"] is None:
        return None
    e = getattr(env, "env", env)
    m = e.sim.model
    sites = [m.site(i).name for i in range(m.nsite)]
    if spec["place"] in sites:
        return np.array(e.sim.data.site_xpos[sites.index(spec["place"])], dtype=np.float64)
    from policy.libero.points import body_name
    return np.array(e.sim.data.body_xpos[e.obj_body_id[body_name(env, spec["place"])]], dtype=np.float64)


def base_pose(env) -> tuple[np.ndarray, np.ndarray]:
    e = getattr(env, "env", env)
    i = e.sim.model.body_name2id("robot0_base")
    return np.array(e.sim.data.body_xpos[i]), np.array(e.sim.data.body_xmat[i]).reshape(3, 3)


def to_base(p, base) -> np.ndarray:
    pos, R = base
    return (np.asarray(p, np.float64) - pos) @ R


# ---------------------------------------------------------------- depth -> point maps
def depth_real(e, d: np.ndarray) -> np.ndarray:
    """MuJoCo normalized depth buffer -> metres (robosuite camera_utils.get_real_depth_map)."""
    m = e.sim.model
    ext = m.stat.extent
    near, far = m.vis.map.znear * ext, m.vis.map.zfar * ext
    return near / (1.0 - d * (1.0 - near / far))


def point_map(env, cam: str, size: int = PM_SIZE, base=None) -> np.ndarray:
    """float32 [3, size, size] xyz in the base frame, upright (top row first), from a live depth render."""
    from policy.libero.points import camera
    e = getattr(env, "env", env)
    _, d = e.sim.render(camera_name=cam, width=size, height=size, depth=True)
    z = depth_real(e, np.asarray(d, np.float64))[::-1]          # OpenGL bottom-up -> top row first
    K, T = camera(env, size, cam)
    v, u = np.mgrid[0:size, 0:size].astype(np.float64)
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z, np.ones_like(z)], -1) @ T.T            # camera (OpenCV) -> world
    xyz = pc[..., :3]
    xyz[z > 5.0] = np.nan                                           # far plane / sky
    if base is not None:
        xyz = to_base(xyz.reshape(-1, 3), base).reshape(size, size, 3)
    return xyz.transpose(2, 0, 1).astype(np.float32)


CAM_NAMES = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}


# ---------------------------------------------------------------- trace one demo
def trace_demo(env, demo, cams=("agentview", "wrist"), size: int = PM_SIZE, pm: bool = True) -> dict:
    sim.reset_to_demo(env, demo)
    e = env.env
    m, d = e.sim.model, e.sim.data
    spec = goal_spec(env)
    states = demo["states"][()]
    names = _body_names(e)
    grip = {i for i, n in enumerate(names) if n.startswith("gripper0_") or n == "robot0_right_hand"}
    robot = {i for i, n in enumerate(names) if n.startswith(("robot0_", "gripper0_", "mount0_"))}
    tgt, main = target_bodies(env, spec)
    eef_site = m.site_name2id("gripper0_grip_site")
    n = len(states)
    c_t, c_o = np.zeros(n, bool), np.zeros(n, bool)
    pos, eef = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    pms = np.zeros((n, len(cams), 3, size, size), np.float16) if pm else None
    base, place = None, None
    for t in range(n):
        e.sim.set_state_from_flattened(states[t])
        e.sim.forward()
        if t == 0:
            base = base_pose(env)
            place = place_point(env, spec)
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 in grip) == (b2 in grip):
                continue
            o = b2 if b1 in grip else b1
            if o in tgt:
                c_t[t] = True
            elif o not in robot:
                c_o[t] = True
        pos[t] = d.body_xpos[main]
        eef[t] = d.site_xpos[eef_site]
        if pm:
            for k, c in enumerate(cams):
                pms[t, k] = point_map(env, CAM_NAMES[c], size, base)
    out = {"contact_target": c_t, "contact_other": c_o, "target_pos": pos, "eef": eef, "n": n,
           "place_pos": place if place is not None else np.full(3, np.nan),
           "base_pos": base[0], "base_rot": base[1], "spec": json.dumps(spec)}
    if pm:
        out["pm"] = pms
    return out


def pm_check(env, demo, tr: dict, cams=("agentview", "wrist")) -> float:
    """Point-map sanity: distance (m) between the target position and the nearest agentview point-map pixel
    around its projection at frame 0 (should be a few cm: the surface of the target)."""
    from policy.libero.points import camera, world_to_pixel
    sim.reset_to_demo(env, demo)
    env.env.sim.set_state_from_flattened(demo["states"][0])
    env.env.sim.forward()
    K, T = camera(env, PM_SIZE, CAM_NAMES[cams[0]])
    u, v, _ = world_to_pixel(tr["target_pos"][0], K, T)
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < PM_SIZE and 0 <= v < PM_SIZE):
        return float("nan")
    win = tr["pm"][0, 0, :, max(0, v - 3):v + 4, max(0, u - 3):u + 4].astype(np.float64).reshape(3, -1).T
    p = to_base(tr["target_pos"][0], (tr["base_pos"], tr["base_rot"]))
    dd = np.linalg.norm(win - p[None], axis=1)
    return float(np.nanmin(dd))


# ---------------------------------------------------------------- segmentation (pure, from traces)
def _runs(b: np.ndarray, gap: int = GAP) -> list[tuple[int, int]]:
    idx = np.flatnonzero(b)
    if not len(idx):
        return []
    runs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            runs.append((int(s), int(prev) + 1))
            s = i
        prev = i
    runs.append((int(s), int(prev) + 1))
    return runs


def _settle(fingers: np.ndarray, t0: int, n: int, tol: float = 2e-3) -> int:
    w = np.abs(fingers).sum(1)
    for t in range(t0 + 2, min(n - 1, t0 + SETTLE_MAX)):
        if abs(w[t + 1] - w[t]) < tol and abs(w[t] - w[t - 1]) < tol:
            return t + 1
    return min(n, t0 + SETTLE_MAX)


def segment(move: str, contact_target: np.ndarray, actions: np.ndarray, fingers: np.ndarray) -> list[dict]:
    """Demo -> [{name, start, end}] covering [0, n). RoboCasa's rules (policy/primitives.segment) with LIBERO's
    gripper slot 6 and finger qpos. Empty list when the gripper never touches the target."""
    n = len(actions)
    closed = actions[:, 6] > 0
    runs = _runs(contact_target)
    if not runs:
        return []
    cs, ce = runs[0][0], runs[-1][1]
    segs, prev = [], 0
    for c0, c1 in _runs(closed, gap=1):
        if c1 <= prev:
            continue
        first = next((t for t in range(prev, min(c1, n)) if contact_target[t]), None)
        if first is None or contact_target[c0:c1].sum() < 5 or c0 < first - 30:
            continue
        a = max(min(first, c0), prev + 1)
        g = max(a + 1, _settle(fingers, c0, n))
        segs += [("reach", prev, a), ("grasp", a, g)]
        if c1 >= n:
            segs.append((move, g, n))
            prev = n
            break
        r_open = _settle(fingers, c1, n)
        lost = next((t for t in range(c1, n) if not contact_target[t]), n)
        r = max(c1 + 1, min(max(r_open, lost), n))
        segs += [(move, g, c1), ("release", c1, r)]
        prev = r
    if segs:
        if prev < n:
            segs.append(("retreat", prev, n))
    else:
        cs = max(cs, 1)
        segs = [("reach", 0, cs), (move, cs, ce)]
        if ce < n:
            segs.append(("retreat", ce, n))
    return [{"name": nm, "start": int(s), "end": int(e)} for nm, s, e in segs if e > s]


def add_points(segs: list[dict], tr: dict) -> list[dict]:
    """Per-segment base-frame target (and goal for moves), as RoboCasa's add_points. Carry goal = the BDDL
    place point when there is one (a region site), else the target's end position."""
    base = (tr["base_pos"], tr["base_rot"])
    tp, eef, place = tr["target_pos"], tr["eef"], tr["place_pos"]
    b = lambda p: np.round(to_base(p, base), 4).tolist()   # noqa: E731
    for sg in segs:
        s, e = sg["start"], sg["end"]
        if sg["name"] == "retreat":
            sg["target"], sg["goal"] = b(eef[e - 1]), None
        elif sg["name"] == "reach":
            sg["target"], sg["goal"] = b(tp[min(e, len(tp) - 1)]), None
        elif sg["name"] in ("grasp", "release"):
            sg["target"], sg["goal"] = b(tp[s]), None
        else:
            goal = place if sg["name"] == "carry" and not np.isnan(place).any() else tp[e - 1]
            sg["target"], sg["goal"] = b(tp[s]), b(goal)
    return segs


LIFT_CUT_M = 0.03        # pick / place cut (Xiatao, Dec 18): the first frame the target is 3 cm up while touched


def lift_frame(tr: dict) -> int | None:
    """First frame where the gripper touches the target and the target is LIFT_CUT_M above its frame-0 height."""
    z = np.asarray(tr["target_pos"])[:, 2]
    up = np.asarray(tr["contact_target"], bool) & (z - z[0] >= LIFT_CUT_M)
    return int(np.argmax(up)) if up.any() else None


def cut_pick_place(move: str, tr: dict) -> list[dict] | None:
    """Higher-granularity labels (Xiatao, Dec 18): a pick-and-place demo is cut once, at the 3 cm lift.
    pick = [0, L) with target = the object at frame 0; place = [L, n) with target = the object at L and goal = the
    BDDL place point (else the object's end position). Other tasks (turn, push, pull) stay one segment over the
    whole demo, named by their move, target = object at frame 0, goal = object at the end. None: no lift found."""
    base = (tr["base_pos"], tr["base_rot"])
    tp, place, n = tr["target_pos"], tr["place_pos"], int(tr["n"])
    b = lambda p: np.round(to_base(p, base), 4).tolist()   # noqa: E731
    if move != "carry":
        return [{"name": move, "start": 0, "end": n, "target": b(tp[0]), "goal": b(tp[n - 1])}]
    L = lift_frame(tr)
    if L is None or L < 1 or L >= n - 1:
        return None
    goal = place if not np.isnan(place).any() else tp[n - 1]
    return [{"name": "pick", "start": 0, "end": L, "target": b(tp[0]), "goal": None},
            {"name": "place", "start": L, "end": n, "target": b(tp[L]), "goal": b(goal)}]


def cmd_pickplace(a) -> None:
    """Write pick / place labels to --out from the traces in --src (traces are linked, not copied)."""
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "traces").exists():
        (out / "traces").symlink_to((src / "traces").resolve())
    for task in a.tasks:
        old = load_labels(str(src), task)
        spec = old["spec"]
        labels, fails = {}, []
        for ep, v in old["episodes"].items():
            fn = _trace_dir(str(src), task) / f"ep_{ep:03d}.npz"
            tr = dict(np.load(fn, allow_pickle=False))
            segs = cut_pick_place(spec["move"], tr)
            if segs is None:
                fails.append((ep, "no 3 cm lift in contact"))
                continue
            labels[ep] = {"segments": segs, "grasp": v["grasp"], "place": v["place"]}
        p = labels_file(str(out), task)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"task": task, "spec": spec, "text": old["text"],
                                 "rules": "policy/libero/prims.py cut_pick_place", "episodes": labels}))
        report(task, labels, fails)


def task_points(tr: dict) -> tuple[list, list | None]:
    """The whole-task 3D command (arm A): grasp = target at frame 0, place = BDDL place point (None for
    fixture tasks), both in the base frame."""
    base = (tr["base_pos"], tr["base_rot"])
    g = np.round(to_base(tr["target_pos"][0], base), 4).tolist()
    p = None if np.isnan(tr["place_pos"]).any() else np.round(to_base(tr["place_pos"], base), 4).tolist()
    return g, p


def command_text(spec: dict) -> str:
    """kv_text-style whole-task text, e.g. 'skill turn on object flat stove', 'skill pick place object
    alphabet soup to basket', 'skill close object white cabinet bottom'."""
    from policy.libero.points import human
    pred = spec["pred"]
    verb = {"on": "pick place", "in": "pick place", "turnon": "turn on", "turnoff": "turn off",
            "close": "close", "open": "open"}[pred]
    if pred in ("close", "open"):
        obj = spec["target"].replace("_region", "").rsplit("_", 1)
        return f"skill {verb} object {human(obj[0])} {obj[1]}"
    parts = ["skill", verb, "object", human(spec["target"])]
    if spec["place"]:
        parts += ["to", human(spec["place"])]
    return " ".join(parts)


def prim_text(name: str) -> str:
    return f"primitive: {name}"


# ---------------------------------------------------------------- CLI
def _trace_dir(root: str, task: str) -> Path:
    return Path(root) / "traces" / task


def labels_file(root: str, task: str) -> Path:
    return Path(root) / "labels" / f"{task.replace('/', '__')}.json"


def _root(a) -> Path | None:
    return Path(a.data_root) if getattr(a, "data_root", None) else None


def cmd_trace(a) -> None:
    import h5py
    from policy.libero.data import demo_path
    for task in a.tasks:
        suite, name = task.split("/")
        from libero.libero import get_libero_path
        import os
        bddl = os.path.join(get_libero_path("bddl_files"), suite, name + ".bddl")
        env = sim.make_env(bddl, size=sim.RAW_SIZE, render=True)
        out = _trace_dir(a.out, task)
        out.mkdir(parents=True, exist_ok=True)
        with h5py.File(demo_path(task, _root(a)), "r") as f:
            keys = sim.demo_keys(f)
            for i, k in enumerate(keys):
                if a.eps and i not in a.eps:
                    continue
                fn = out / f"ep_{i:03d}.npz"
                if fn.exists() and not a.force:
                    continue
                tr = trace_demo(env, f["data"][k], pm=not a.no_pm)
                chk = pm_check(env, f["data"][k], tr) if not a.no_pm and i < 3 else float("nan")   # before pm is split off
                if "pm" in tr:      # point maps uncompressed for memory-mapped reads in training
                    np.save(out / f"ep_{i:03d}_pm.npy", tr.pop("pm"))
                np.savez_compressed(fn, **tr)
                print(task, i, "frames", tr["n"], "target contact", int(tr["contact_target"].sum()),
                      "pm_check_cm", round(100 * chk, 1), flush=True)
        env.close()


def cmd_segment(a) -> None:
    from policy.libero.data import load_task_table
    for task in a.tasks:
        tb = load_task_table(task, _root(a))
        labels, fails, spec = {}, [], None
        for ep in range(len(tb["lens"])):
            fn = _trace_dir(a.out, task) / f"ep_{ep:03d}.npz"
            if not fn.exists():
                continue
            tr = dict(np.load(fn, allow_pickle=False))
            spec = json.loads(str(tr["spec"]))
            s0, n = int(tb["starts"][ep]), int(tb["lens"][ep])
            if int(tr["n"]) != n:
                fails.append((ep, f"trace {int(tr['n'])} vs demo {n} frames"))
                continue
            st, ac = tb["states"][s0:s0 + n], tb["actions"][s0:s0 + n]
            segs = segment(spec["move"], tr["contact_target"], ac, st[:, 6:8])
            if not segs:
                fails.append((ep, "no target contact"))
                continue
            g, p = task_points(tr)
            labels[ep] = {"segments": add_points(segs, tr), "grasp": g, "place": p}
        p = labels_file(a.out, task)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"task": task, "spec": spec, "text": command_text(spec) if spec else "",
                                 "rules": "policy/libero/prims.py", "episodes": labels}))
        report(task, labels, fails)


def report(task: str, labels: dict, fails: list) -> None:
    seqs, lens = {}, {}
    for v in labels.values():
        k = " ".join(s["name"] for s in v["segments"])
        seqs[k] = seqs.get(k, 0) + 1
        for s in v["segments"]:
            lens.setdefault(s["name"], []).append(s["end"] - s["start"])
    print(f"== {task}: {len(labels)} demos segmented, {len(fails)} failed")
    for k, v in sorted(seqs.items(), key=lambda kv: -kv[1]):
        print(f"   {v:4d}  {k}")
    for k, a in lens.items():
        a = np.array(a)
        print(f"   {k:8s} n={len(a):4d}  len median {np.median(a):.0f}  p10 {np.percentile(a, 10):.0f}  "
              f"p90 {np.percentile(a, 90):.0f}")
    for ep, why in fails[:10]:
        print("   fail", ep, why)


def pm_file(root: str, task: str, ep: int) -> Path:
    return _trace_dir(root, task) / f"ep_{ep:03d}_pm.npy"


def load_labels(root: str, task: str) -> dict:
    d = json.loads(labels_file(root, task).read_text())
    d["episodes"] = {int(k): v for k, v in d["episodes"].items()}
    return d


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("trace", "segment"):
        p = sub.add_parser(nm)
        p.add_argument("--tasks", nargs="+", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--data-root", default=None, help="demo folder (<suite>/<task>_demo.hdf5), default $LIBERO_DATA")
        if nm == "trace":
            p.add_argument("--eps", type=int, nargs="*", default=None)
            p.add_argument("--force", action="store_true")
            p.add_argument("--no-pm", action="store_true")
    p = sub.add_parser("pickplace", help="pick / place labels cut at the 3 cm lift, from existing traces")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--src", required=True, help="a trace + segment output folder")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"trace": cmd_trace, "segment": cmd_segment, "pickplace": cmd_pickplace}[a.cmd](a)


if __name__ == "__main__":
    main()
