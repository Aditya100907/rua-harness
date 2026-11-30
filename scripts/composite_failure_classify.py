"""Classify failed composite episodes by the first point of failure and its cause (docs/composite_failures.md).

Reads the per-episode folders written by scripts/composite_failure_trace.py (trace.npz, demo_trace.npz, demo.json,
chain.json) and the composite and atomic LeRobot parquet files, and writes one row per episode. Simulator state is
used for diagnosis only.

Taxonomy (fixed before looking at the traces; first matching rule wins, applied to the first failed step):
  init_error        the run crashed, or the rerun's start differs from the demo's start
  navigation        the step is NavigateKitchen and the base does not reach the demo's base pose (0.3 m, 0.5 rad),
                    or the demo moves the base more than 0.15 m in this step and the policy moves it less than
                    half that, and the target is not reached
  undone_later      an earlier step's goal was met but no longer holds when this step starts (e.g. drawer closed
                    again, object dropped back)
  seam_pose         not the first step, the hand starts more than 0.15 m from where the demo's hand is at this
                    step's start (robot base frame), and the target is not reached
  wrong_target      target not reached, and the hand grasped another object, or (fixture steps) moved another
                    fixture joint by more than 0.1. Tightened after the first 18 episodes: pushing an object or
                    bumping a cabinet door on the way (pick steps) is collateral contact, recorded in the detail of
                    never_reaches, not a wrong target
  never_reaches     the hand never comes within 6 cm of the step's key point (the demo's grasp or contact point,
                    carried with the target object if it moves)
  grasp_miss        reached, but never grasped the target (pick), or the target joint moved under 10% of the demo's
                    motion (fixture), or no press (button/knob)
  partial           fixture joint moved 10% or more of the demo's motion but never reached the goal
  grasp_drop        grasped the target but never raised it 3 cm, or lost it before the place step
  place_miss        carried the target into the place step and released it (or ended) outside the goal
  done_undone       the step's goal was met at some point in the step but not at its end (the skill kept going)
  other             none of the above
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

# per composite: the stage flag (policy.composite progress string) that is the goal of each segment; None = state check
GOAL_FLAG = {"DeliverStraw": ["drawer_open", "lifted", None, "in_cup"],
             "StackBowlsCabinet": ["smaller_lifted", "smaller_in_cab", "larger_lifted", "larger_in_cab"],
             "KettleBoiling": ["lifted", "on_burner", "burner_on"],
             "WashLettuce": ["water_on", "lifted", "under_water"],
             "PrepareCoffee": ["lifted", "placed", "pressed"]}
REACH = 0.06
CONTROL_HZ = 20


def flags(s: str) -> dict:
    return {kv.split("=")[0]: kv.split("=")[1] == "1" for kv in s.split() if "=" in kv}


def rot_inv_apply(yaw: float, v) -> np.ndarray:
    c, s = np.cos(-yaw), np.sin(-yaw)
    v = np.asarray(v, float)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def parquet_states(ds: Path, ep: int):
    import pandas as pd
    f = next(ds.glob(f"data/*/episode_{ep:06d}.parquet"))
    df = pd.read_parquet(f, columns=["observation.state", "action"])
    return np.stack(df["observation.state"].to_list()), np.stack(df["action"].to_list())


def _quat_yaw(q) -> float:
    from scipy.spatial.transform import Rotation as R
    return float(R.from_quat(q).as_euler("xyz")[2])


def key_frame(st, act, s: int, e: int) -> int:
    """First gripper-close frame in [s, e], else the frame where the hand is farthest from its position at s."""
    closes = np.where(act[s:e + 1, 11] > 0)[0]
    if len(closes):
        return s + int(closes[0])
    w = world_eef(st[s:e + 1])
    return s + int(np.argmax(np.linalg.norm(w - w[0], axis=1)))


def world_eef(st) -> np.ndarray:
    from scipy.spatial.transform import Rotation as R
    return st[:, 0:3] + R.from_quat(st[:, 3:7]).apply(st[:, 7:10])


def key_in_base(st, act, s: int, e: int) -> np.ndarray:
    """Key point in the base frame at the segment's start (from the 16-number state, same for atomic and composite)."""
    k = key_frame(st, act, s, e)
    return rot_inv_apply(_quat_yaw(st[s, 3:7]), world_eef(st[k:k + 1])[0] - st[s, 0:3])


def atomic_cloud(task: str, n: int = 200) -> dict:
    """Key points (base frame at frame 0) and frame-0 hand positions over the first n atomic demos of `task`."""
    from policy import paths
    hits = sorted((paths.data_base() / "v1.0" / "target" / "atomic" / task).glob("*/lerobot"))
    ds = hits[-1]
    keys, hands = [], []
    for ep in range(n):
        try:
            st, act = parquet_states(ds, ep)
        except StopIteration:
            break
        keys.append(key_in_base(st, act, 0, len(st) - 1))
        hands.append(st[0, 7:10])
    keys, hands = np.array(keys), np.array(hands)
    d = np.linalg.norm(keys[:, None] - keys[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return {"keys": keys, "hands": hands, "nn95": float(np.percentile(d.min(1), 95)),
            "hand_med": np.median(hands, 0)}


def classify(d: Path, task: str, ep: int, orig: dict, atomic: dict) -> dict:
    from policy import composite
    tr = dict(np.load(d / "trace.npz", allow_pickle=False))
    dm = dict(np.load(d / "demo_trace.npz", allow_pickle=False))
    ref = json.loads((d / "demo.json").read_text())
    ch = json.loads((d / "chain.json").read_text())
    chain = ch["chain"]
    objs = [str(x) for x in tr["objs"]]
    fxn = [str(x) for x in tr["fx_names"]]
    seg = tr["seg"]
    ds = composite.composite_dir(task)
    cst, cact = parquet_states(ds, ep)
    dt = dm["t"]
    row = {"task": task, "episode": ep, "orig_progress": orig.get("progress", ""), "rerun_progress": ch["progress"],
           "rerun_matches": orig.get("progress", "") == ch["progress"], "steps_total": int(ch["steps"])}
    results = []
    for k, g in enumerate(ref):
        idx = np.where(seg == k)[0]
        if not len(idx):
            break
        di = np.where((dt >= g["start"]) & (dt <= g["end"]))[0]
        # demo target object / joint / step type
        dg = dm["grasped"][di]
        gcount = dg.sum(0)
        tobj = int(np.argmax(gcount)) if gcount.max() > 0 else None
        dq = dm["fxq"][di]
        dmove = dq[-1] - dq[0] if len(dq) else np.zeros(0)
        tj = int(np.argmax(np.abs(dmove))) if len(dmove) and np.abs(dmove).max() > 0.05 else None
        held_at_start = tobj is not None and bool(dg[0, tobj])
        name = g["name"]
        if name == "NavigateKitchen":
            stype = "nav"
        elif tobj is not None and held_at_start:
            stype = "place"
        elif tobj is not None:
            stype = "pick"
        elif tj is not None:
            stype = "fixture"
        else:
            stype = "press"
        # key point in world (for pick/place it follows the object: demo offset from the object at the key frame)
        kf = key_frame(cst, cact, g["start"], g["end"])
        kdi = int(np.argmin(np.abs(dt - kf)))
        key_world = dm["eef"][kdi]
        eef = tr["eef"][idx]
        if stype in ("pick",) and tobj is not None:
            off = dm["eef"][kdi] - dm["obj"][kdi, tobj]
            target = tr["obj"][idx, tobj] + off
        else:
            target = np.repeat(key_world[None], len(idx), 0)
        dist = np.linalg.norm(eef - target, axis=1)
        min_dist = float(dist.min())
        t_min = int(idx[int(dist.argmin())])
        reached = min_dist <= REACH
        grasped = tr["grasped"][idx]
        g_t = bool(grasped[:, tobj].any()) if tobj is not None else False
        others = [o for o in range(len(objs)) if o != tobj]
        g_other = [objs[o] for o in others if grasped[:, o].any()]
        moved_other = []
        for o in others:
            p = tr["obj"][idx, o]
            if np.linalg.norm(p - p[0], axis=1).max() > 0.03 and np.linalg.norm(eef - p, axis=1).min() < 0.05:
                moved_other.append(objs[o])
        fq = tr["fxq"][idx]
        jmove = np.abs(fq - fq[0]).max(0) if len(fq) else np.zeros(0)
        fx_other = [fxn[j] for j in range(len(fxn)) if j != tj and jmove[j] > 0.1]
        frac = None
        if tj is not None and len(fq):
            sgn = np.sign(dmove[tj])
            frac = float(((fq[:, tj] - fq[0, tj]) * sgn).max() / abs(dmove[tj]))
        rise = float((tr["obj"][idx, tobj, 2] - tr["obj"][idx[0], tobj, 2]).max()) if tobj is not None else None
        # step goal
        fl = GOAL_FLAG[task][k] if k < len(GOAL_FLAG[task]) else None
        stage = flags(chain[k]["stage_after"]) if k < len(chain) else {}
        if stype == "nav":
            eb = ref[k]["end_state"]
            bd = float(np.linalg.norm(tr["base"][idx[-1], :2] - np.array(eb["base"][:2])))
            yd = float(abs(np.angle(np.exp(1j * (tr["yaw"][idx[-1]] - eb["yaw"])))))
            ok = bd < 0.3 and yd < 0.5
            ok_end = ok
        elif stype == "pick":
            ok = bool(g_t and rise is not None and rise > 0.03)
            ok_end = ok
        else:
            ok = bool(stage.get(fl, False)) if fl else False
            if stype == "fixture" and frac is not None:
                ok_end = float((fq[-1, tj] - fq[0, tj]) * np.sign(dmove[tj]) / abs(dmove[tj])) >= 0.5 if ok else False
            else:
                ok_end = ok
        # seam: hand offset from the demo's hand at this step's start, robot base frame
        b0 = tr["base"][idx[0]]
        hand_roll = rot_inv_apply(tr["yaw"][idx[0]], tr["eef"][idx[0]] - b0)
        ds_i = int(np.argmin(np.abs(dt - g["start"])))
        hand_demo = rot_inv_apply(dm["yaw"][ds_i], dm["eef"][ds_i] - dm["base"][ds_i])
        seam_off = float(np.linalg.norm(hand_roll - hand_demo))
        base_off = float(np.linalg.norm(b0[:2] - dm["base"][ds_i][:2]))
        base_moved = float(np.linalg.norm(tr["base"][idx] [:, :2] - b0[:2], axis=1).max())
        tail = eef[-100:]
        stalled = bool(np.linalg.norm(np.diff(tail, axis=0), axis=1).sum() < 0.02) if len(tail) > 1 else False
        kb = key_in_base(cst, cact, g["start"], g["end"])
        at = composite.atomic_for(name, g["lang"])
        nn = thr = None
        if at in atomic:
            nn = float(np.linalg.norm(atomic[at]["keys"] - kb, axis=1).min())
            thr = atomic[at]["nn95"]
        results.append(dict(k=k, name=name, lang=g["lang"], stype=stype, ok=ok, ok_end=ok_end, min_dist=min_dist,
                            t_min=t_min, reached=reached, g_t=g_t, g_other=g_other, moved_other=moved_other,
                            fx_other=fx_other, frac=frac, rise=rise, seam_off=seam_off, base_off=base_off,
                            base_moved=base_moved, demo_base_path=g["base_path_max"], stalled=stalled,
                            steps=len(idx), t0=int(idx[0]), fingers_end=float(tr["fingers"][idx[-1]].mean()),
                            held_start=bool(grasped[0, tobj]) if tobj is not None else None,
                            tobj=objs[tobj] if tobj is not None else "", tj=fxn[tj] if tj is not None else "",
                            key_nn=nn, key_nn_thr=thr, atomic=at, key_dist_base=float(np.linalg.norm(kb[:2]))))
    fail = next((r for r in results if not r["ok"]), None)
    row["n_steps"] = len(ref)
    row["steps_passed"] = sum(1 for r in results if r["ok"])
    if fail is None:
        row.update(cause="other", detail="every step passed by these checks but the task failed")
        return row
    k = fail["k"]
    prev = results[k - 1] if k > 0 else None
    cause, detail = None, ""
    needs_base = fail["stype"] == "nav" or fail["demo_base_path"] > 0.15
    if fail["stype"] == "nav":
        cause = "navigation"
        detail = f"base moved {fail['base_moved']:.2f} m (demo {fail['demo_base_path']:.2f} m)"
    elif needs_base and fail["base_moved"] < 0.5 * fail["demo_base_path"] and not fail["reached"]:
        cause = "navigation"
        detail = f"demo moves the base {fail['demo_base_path']:.2f} m in this step, policy {fail['base_moved']:.2f} m"
    elif prev is not None and prev["ok"] and not prev["ok_end"]:
        cause, detail = "undone_later", f"step {k - 1} goal met then undone"
    elif prev is not None and prev["stype"] == "pick" and fail["stype"] == "place" and not fail["held_start"]:
        cause, detail = "grasp_drop", "object picked in the previous step is not in hand when the place step starts"
    elif k > 0 and fail["seam_off"] > 0.15 and not fail["reached"]:
        cause, detail = "seam_pose", f"hand {fail['seam_off']:.2f} m from the demo's hand at this step's start"
    elif not fail["reached"] and (fail["g_other"] or (fail["stype"] == "fixture" and fail["fx_other"])):
        cause = "wrong_target"
        detail = "; ".join(x for x in [("grasped " + ",".join(fail["g_other"])) if fail["g_other"] else "",
                                       ("moved fixture " + ",".join(fail["fx_other"])) if fail["fx_other"] else ""] if x)
    elif not fail["reached"]:
        cause, detail = "never_reaches", f"closest {fail['min_dist']:.2f} m"
        bumped = fail["moved_other"] + fail["fx_other"]
        if bumped:
            detail += "; on the way moved " + ",".join(bumped)
    elif fail["stype"] == "pick":
        cause = "grasp_drop" if fail["g_t"] else "grasp_miss"
        detail = (f"grasped, rise {fail['rise']:.3f} m" if fail["g_t"] else f"reached ({fail['min_dist']:.2f} m), no grasp")
    elif fail["stype"] == "fixture":
        if fail["frac"] is not None and fail["frac"] >= 0.1:
            cause, detail = ("done_undone" if fail["frac"] >= 0.5 else "partial"), f"joint reached {fail['frac']:.0%} of the demo's motion"
        else:
            cause, detail = "grasp_miss", f"reached ({fail['min_dist']:.2f} m), joint moved {0 if fail['frac'] is None else fail['frac']:.0%}"
    elif fail["stype"] == "place":
        cause, detail = "place_miss", "carried, not placed in the goal"
    elif fail["stype"] == "press":
        cause, detail = "grasp_miss", f"reached ({fail['min_dist']:.2f} m), no press"
    else:
        cause = "other"
    row.update(first_fail_step=k, first_fail_name=fail["name"], subtask=fail["lang"], step_type=fail["stype"],
               cause=cause, detail=detail, target=fail["tobj"] or fail["tj"],
               min_dist_m=round(fail["min_dist"], 3), reached=fail["reached"], grasped_target=fail["g_t"],
               grasped_other=",".join(fail["g_other"]), moved_other=",".join(fail["moved_other"]),
               other_fixture_moved=",".join(fail["fx_other"]),
               target_joint_frac=None if fail["frac"] is None else round(fail["frac"], 2),
               obj_rise_m=None if fail["rise"] is None else round(fail["rise"], 3),
               base_moved_m=round(fail["base_moved"], 3), demo_base_path_m=fail["demo_base_path"],
               base_off_demo_m=round(fail["base_off"], 3), seam_hand_off_m=round(fail["seam_off"], 3),
               key_dist_from_base_m=round(fail["key_dist_base"], 3), atomic_stats=fail["atomic"],
               key_nn_atomic_m=None if fail["key_nn"] is None else round(fail["key_nn"], 3),
               key_nn_atomic_thr_m=None if fail["key_nn_thr"] is None else round(fail["key_nn_thr"], 3),
               key_in_atomic_range=None if fail["key_nn"] is None else fail["key_nn"] <= fail["key_nn_thr"],
               gripper_end_m=round(fail["fingers_end"], 4), stalled_end=fail["stalled"],
               fail_step_start_s=fail["t0"] / CONTROL_HZ, fail_step_steps=fail["steps"],
               closest_at_s=fail["t_min"] / CONTROL_HZ,
               steps_detail=json.dumps([{x: r[x] for x in ("k", "stype", "ok", "min_dist", "g_t", "frac", "seam_off",
                                                           "base_moved", "demo_base_path")} for r in results],
                                       default=lambda v: round(v, 3) if isinstance(v, float) else str(v)))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="runs/composite_failures")
    ap.add_argument("--out", required=True)
    ap.add_argument("--orig", nargs="+", required=True, help="original composite CSVs")
    args = ap.parse_args()
    from policy import composite
    orig = {}
    for f in args.orig:
        for r in csv.DictReader(open(f)):
            orig[(r["task"], int(r["episode"]))] = r
    eps = sorted(Path(args.dir).glob("*_ep??"))
    need = set()
    for d in eps:
        if (d / "demo.json").exists():
            for g in json.loads((d / "demo.json").read_text()):
                need.add(composite.atomic_for(g["name"], g["lang"]))
    atomic = {}
    for a in sorted(need):
        if a != "NavigateKitchen":
            atomic[a] = atomic_cloud(a)
            print("atomic", a, len(atomic[a]["keys"]), "nn95", round(atomic[a]["nn95"], 3), flush=True)
    rows = []
    for d in eps:
        m = re.match(r"(\w+)_ep(\d+)$", d.name)
        task, ep = m.group(1), int(m.group(2))
        if not all((d / f).exists() for f in ("trace.npz", "demo_trace.npz", "demo.json", "chain.json")):
            rows.append({"task": task, "episode": ep, "cause": "init_error", "detail": "missing trace files"})
            continue
        r = classify(d, task, ep, orig.get((task, ep), {}), atomic)
        r["frames"] = str(d / "frames")
        rows.append(r)
        print(task, ep, r.get("first_fail_step"), r.get("cause"), r.get("detail"), flush=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
