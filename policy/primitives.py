"""Primitives track (Adi, Dec 1, after Xiatao's note): cut each atomic demo into skills smaller than a RoboCasa task.

Primitives: reach (free move to pre-contact), grasp, a constrained move (pull, push, turn, lift, carry), release,
retreat. Neither the atomic human demos nor the MimicGen demos carry subtask labels (only the task text), and
RoboCasa's subtask labelers cover composite tasks only, so the cuts come from two event streams:
  gripper command   action slot 11 (> 0 closes), as in policy/label_commands.py
  gripper contact   replaying the demo's saved simulator states (extras/.../states.npz) and checking MuJoCo
                    contacts between gripper bodies (gripper0_*, robot0_right_hand) and the task's target
                    (the object body `obj_*` for pick-like tasks, the fixture's bodies otherwise)
A close command counts as a grasp only if the gripper touches the target while closed (microwave demos close
the gripper early and press the button with closed fingers).

Rules (frames are demo frame indices, segments are [start, end)):
  grasp tasks    reach [0, a) with a = first target contact or the grasp close if earlier;
                 grasp [a, g) with g = close + fingers settled; move [g, o) to the next open o (or the end);
                 release [o, r) with r = fingers settled open or contact lost; retreat [r, end)
  no-grasp tasks reach [0, cs); move [cs, ce + 1) over the target contacts (gaps under GAP frames merged);
                 retreat [ce + 1, end)
Points (world frame, in the label file; the dataset turns them into base-frame points like the 3D command):
  reach, grasp, release: target = the target position at the segment start (object body, or the task's part:
  handle, button, knob, from simlib.truth.target_part); moves: target = start position, goal = end position;
  retreat: target = gripper position at the segment end.

    python -m policy.primitives trace --tasks OpenDrawer --eps 0-499        # simulator replay (CPU, sbatch)
    python -m policy.primitives segment --tasks OpenDrawer                  # traces -> labels json + report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PRIMS = ("reach", "grasp", "carry", "pull", "push", "turn", "lift", "release", "retreat")
MOVE = {
    "PickPlaceCounterToCabinet": "carry", "PickPlaceCounterToStove": "carry", "PickPlaceDrawerToCounter": "carry",
    "PickPlaceSinkToCounter": "carry", "PickPlaceToasterToCounter": "carry", "CoffeeSetupMug": "carry",
    "CloseBlenderLid": "carry",
    "OpenDrawer": "pull", "OpenCabinet": "pull", "SlideDishwasherRack": "pull",
    "CloseFridge": "push", "CloseToasterOvenDoor": "push", "TurnOnMicrowave": "push", "TurnOnElectricKettle": "push",
    "TurnOffStove": "turn", "TurnOnSinkFaucet": "turn", "OpenStandMixerHead": "lift",
}
OBJECT_TASKS = ("PickPlace", "CoffeeSetupMug")
GAP = 5            # contact gaps shorter than this many frames are merged
SETTLE_MAX = 15    # at most this many frames for the fingers to settle after a close / open command


def prim_text(name: str) -> str:
    return f"primitive: {name}"


def _object_task(task: str) -> bool:
    return task.startswith(OBJECT_TASKS)


def traces_dir() -> Path:
    from policy import paths
    return paths.frames_base().parent / "primitives" / "traces"


def labels_path(task: str, base: Path | None = None) -> Path:
    from policy import paths
    return (base or paths.frames_base().parent / "primitives" / "labels") / f"{task}.json"


def load_segments(task: str, base: Path | None = None) -> dict[int, list[dict]]:
    """{episode: segments} from the label file (episodes that failed segmentation are absent)."""
    d = json.loads(labels_path(task, base).read_text())["episodes"]
    return {int(k): v for k, v in d.items()}


def train_episodes(tasks: list[str], base: Path | None, holdout: int) -> dict[str, list[int]]:
    """Segmented episodes per task, minus the last `holdout` demos (kept for primitive scoring from demo states)."""
    from policy import paths
    from policy.extract_frames import episode_lengths
    out = {}
    for t in tasks:
        n = len(episode_lengths(paths.task_dir(t)))
        out[t] = sorted(e for e in load_segments(t, base) if e < n - holdout)
    return out


# ---------------------------------------------------------------- simulator replay
def _target_bodies(env, task: str) -> tuple[set[int], str]:
    m = env.sim.model
    names = [m.body(i).name for i in range(m.nbody)]
    if _object_task(task):
        pre = "obj_"
    elif task == "CloseBlenderLid":
        # the lid is the blender's auxiliary body, e.g. blender_main_group_auxiliary_main_group_main
        ids = {i for i, n in enumerate(names) if n.startswith("blender") and "_auxiliary" in n}
        return ids, "blender*_auxiliary"
    else:
        from simlib.truth import target_part
        pre = target_part(env, task).fixture + "_"
    ids = {i for i, n in enumerate(names) if n.startswith(pre)}
    return ids, pre


def trace_episode(env, task: str, ep: int) -> dict:
    """Replay demo `ep` through its saved states. Per frame: gripper touches the target / anything else (not the
    robot), and the target position (object body, or the task's part)."""
    from policy import paths, sim
    ds = paths.task_dir(task)
    sim.reset_to_episode(env, ds, ep)
    states, _, _ = sim.episode_extras(ds, ep)
    m, d = env.sim.model, env.sim.data
    names = [m.body(i).name for i in range(m.nbody)]
    grip = {i for i, n in enumerate(names) if n.startswith("gripper0_") or n == "robot0_right_hand"}
    robot = {i for i, n in enumerate(names) if n.startswith(("robot0_", "gripper0_", "mobilebase0_"))}
    tgt, pre = _target_bodies(env, task)
    obj_body = None
    if _object_task(task):
        obj_body = next(i for i, n in enumerate(names) if n == "obj_main" or (n.startswith("obj_") and
                                                                               m.body_parentid[i] == 0))
    # fixture orientation at frame 0 (root = lowest body id with the fixture's prefix): move goals are stored as
    # displacements in this frame too, so an oracle goal can be built in a kitchen with no demo
    env.sim.set_state_from_flattened(states[0])
    env.sim.forward()
    fix_xmat = np.eye(3) if obj_body is not None or not tgt else d.xmat[min(tgt)].reshape(3, 3).copy()
    n = len(states)
    c_t, c_o, pos = np.zeros(n, bool), np.zeros(n, bool), np.full((n, 3), np.nan)
    from simlib.truth import target_part
    for t in range(n):
        env.sim.set_state_from_flattened(states[t])
        env.sim.forward()
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 in grip) == (b2 in grip):
                continue
            o = b2 if b1 in grip else b1
            if o in tgt:
                c_t[t] = True
            elif o not in robot:
                c_o[t] = True
        if obj_body is not None:
            pos[t] = d.xpos[obj_body]
        else:
            try:
                pos[t] = target_part(env, task).pos
            except LookupError:
                pass
    return {"contact_target": c_t, "contact_other": c_o, "target_pos": pos, "prefix": pre, "n": n,
            "fixture_xmat": fix_xmat}


# ---------------------------------------------------------------- segmentation (pure, from traces)
def _runs(b: np.ndarray, gap: int = GAP) -> list[tuple[int, int]]:
    """[start, end) runs of True, merging gaps shorter than `gap`."""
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
    """First frame after t0 where the finger opening stops changing (at most SETTLE_MAX frames)."""
    w = np.abs(fingers).sum(1)
    for t in range(t0 + 2, min(n - 1, t0 + SETTLE_MAX)):
        if abs(w[t + 1] - w[t]) < tol and abs(w[t] - w[t - 1]) < tol:
            return t + 1
    return min(n, t0 + SETTLE_MAX)


def segment(task: str, contact_target: np.ndarray, actions: np.ndarray, states: np.ndarray) -> list[dict]:
    """Demo -> [{name, start, end}] covering [0, n). Empty list when no target contact is found."""
    n = len(actions)
    closed = actions[:, 11] > 0
    fingers = states[:, 14:16]
    runs = _runs(contact_target)
    if not runs:
        return []
    cs, ce = runs[0][0], runs[-1][1]
    move = MOVE[task]
    # grasp cycles: a close command whose closed stretch overlaps target contact for at least 5 frames. Several
    # cycles happen (double cabinet doors: grasp, pull, release, then the second door); between two cycles the
    # gripper's move to the next part is a reach. A close more than 30 frames before the cycle's first contact is
    # a closed-finger push, not a grasp.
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
        if c1 >= n:                                   # holds to the end (drawer, door demos end on success)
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


def add_points(segs: list[dict], target_pos: np.ndarray, eef: np.ndarray) -> list[dict]:
    for sg in segs:
        s, e = sg["start"], sg["end"]
        tp = lambda t: None if np.isnan(target_pos[t]).any() else np.round(target_pos[t], 4).tolist()  # noqa: E731
        if sg["name"] == "retreat":
            sg["target_world"], sg["goal_world"] = np.round(eef[e - 1], 4).tolist(), None
        elif sg["name"] in ("reach", "grasp", "release"):
            sg["target_world"], sg["goal_world"] = tp(min(e - 1, len(target_pos) - 1) if sg["name"] == "reach" else s), None
        else:
            sg["target_world"], sg["goal_world"] = tp(s), tp(e - 1)
    return segs


# ---------------------------------------------------------------- CLI
def _eps(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def cmd_trace(args) -> None:
    from policy import paths, sim
    for task in args.tasks:
        out = traces_dir() / task
        out.mkdir(parents=True, exist_ok=True)
        env = sim.make_env(paths.task_dir(task), cams=None)
        for ep in _eps(args.eps):
            f = out / f"ep_{ep:06d}.npz"
            if f.exists() and not args.force:
                continue
            try:
                tr = trace_episode(env, task, ep)
            except (FileNotFoundError, StopIteration) as e:
                print(task, ep, "skip:", e, flush=True)
                continue
            np.savez_compressed(f, **{k: v for k, v in tr.items() if k != "prefix"}, prefix=tr["prefix"])
            print(task, ep, "contact frames", int(tr["contact_target"].sum()), "of", tr["n"], flush=True)


def cmd_segment(args) -> None:
    from policy.data import load_task_table
    from policy.label_commands import eef_world, world_to_base
    for task in args.tasks:
        tb = load_task_table(task)
        labels, fails = {}, []
        for ep in range(len(tb["lens"])):
            f = traces_dir() / task / f"ep_{ep:06d}.npz"
            if not f.exists():
                continue
            tr = np.load(f)
            s0, n = int(tb["starts"][ep]), int(tb["lens"][ep])
            st, ac = tb["states"][s0:s0 + n], tb["actions"][s0:s0 + n]
            if len(tr["contact_target"]) != n:
                fails.append((ep, f"trace {len(tr['contact_target'])} vs parquet {n} frames"))
                continue
            segs = segment(task, tr["contact_target"], ac, st)
            if not segs:
                fails.append((ep, "no target contact"))
                continue
            segs = add_points(segs, tr["target_pos"], eef_world(st))
            fx = tr["fixture_xmat"] if "fixture_xmat" in tr else np.eye(3)
            for sg in segs:      # move displacement in the fixture frame (oracle goals in demo-free kitchens)
                if sg.get("goal_world") and sg.get("target_world"):
                    sg["disp_fixture"] = np.round(fx.T @ (np.subtract(sg["goal_world"], sg["target_world"])), 4).tolist()
                sg["target_base0"] = (np.round(world_to_base(np.asarray(sg["target_world"]), st[sg["start"]]), 4).tolist()
                                      if sg.get("target_world") else None)
            labels[ep] = segs
        p = labels_path(task, Path(args.out) if args.out else None)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"task": task, "rules": "policy/primitives.py", "episodes": labels}))
        report(task, labels, fails)


def report(task: str, labels: dict, fails: list) -> None:
    seqs: dict = {}
    lens: dict = {}
    for segs in labels.values():
        seqs[" ".join(s["name"] for s in segs)] = seqs.get(" ".join(s["name"] for s in segs), 0) + 1
        for s in segs:
            lens.setdefault(s["name"], []).append(s["end"] - s["start"])
    print(f"== {task}: {len(labels)} demos segmented, {len(fails)} failed")
    for k, v in sorted(seqs.items(), key=lambda kv: -kv[1]):
        print(f"   {v:4d}  {k}")
    for k in PRIMS:
        if k in lens:
            a = np.array(lens[k])
            print(f"   {k:8s} n={len(a):4d}  len median {np.median(a):.0f}  p10 {np.percentile(a, 10):.0f}  "
                  f"p90 {np.percentile(a, 90):.0f}")
    for ep, why in fails[:10]:
        print("   fail", ep, why)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("trace")
    a.add_argument("--tasks", nargs="+", required=True)
    a.add_argument("--eps", default="0-499")
    a.add_argument("--force", action="store_true")
    b = sub.add_parser("segment")
    b.add_argument("--tasks", nargs="+", required=True)
    b.add_argument("--out", default=None)
    args = ap.parse_args()
    {"trace": cmd_trace, "segment": cmd_segment}[args.cmd](args)


if __name__ == "__main__":
    main()
