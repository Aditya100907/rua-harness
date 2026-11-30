"""How varied are the start states in each training source? (varied-starts helper, Nov 29; docs/varied_starts.md)

For every episode (atomic sources) or subtask segment (composite sources) it takes the first frame's gripper pose in
the robot base frame (state16 7:10 position, 10:14 quaternion xyzw) and reports its distance from the pooled demo
frame-0 home pose (policy/home_poses.json "default", the pose homing drives to) and from the first frame of the
source's median episode. The chain-ladder seam starts 40 to 61 cm from home (journal Nov 29 17:30), the agent's
hand-offs 0.1 to 72 cm.

    python scripts/start_spread.py --sources OpenDrawer OpenDrawer__mg OpenDrawer__pre composite:DeliverStraw \
        --out runs/start_spread.json
Composite sources skip episodes 0-19 (the evaluation scenes), as training does.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy import homing


def rot_deg(q, q0) -> np.ndarray:
    rv = np.stack([homing.quat_to_rotvec(homing.quat_mul(q0, homing.quat_inv(qi))) for qi in q])
    return np.degrees(np.linalg.norm(rv, axis=1))


def starts(src: str) -> tuple[np.ndarray, np.ndarray]:
    """First-frame states of every episode or segment, and every frame's state (for coverage)."""
    from policy.data import load_composite_table, load_task_table
    if src.startswith("composite:"):
        tb = load_composite_table(src.split(":", 1)[1])
    else:
        tb = load_task_table(src)
    return tb["states"][tb["starts"][: len(tb["lens"])]], tb["states"]


def summary(s0: np.ndarray, allst: np.ndarray, home: dict) -> dict:
    d = np.linalg.norm(s0[:, 7:10] - np.asarray(home["pos"]), axis=1) * 100
    r = rot_deg(s0[:, 10:14], np.asarray(home["quat"]))
    dall = np.linalg.norm(allst[:, 7:10] - np.asarray(home["pos"]), axis=1) * 100
    q = lambda x, p: round(float(np.quantile(x, p)), 1)
    return {"n_starts": int(len(s0)), "frames": int(len(allst)),
            "start_cm": {"median": q(d, .5), "p90": q(d, .9), "max": q(d, 1.0)},
            "start_deg": {"median": q(r, .5), "p90": q(r, .9)},
            "starts_over_5cm": round(float(np.mean(d > 5)), 3), "starts_over_20cm": round(float(np.mean(d > 20)), 3),
            "starts_over_40cm": round(float(np.mean(d > 40)), 3),
            "frames_over_40cm": round(float(np.mean(dall > 40)), 3),
            "start_grip_width_median": round(float(np.median(s0[:, 14] - s0[:, 15])), 4)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    home = homing.home_pose(None)
    out = {}
    for src in a.sources:
        try:
            s0, allst = starts(src)
        except Exception as e:     # a source not downloaded yet
            out[src] = {"error": repr(e)[:200]}
            print(src, "ERROR", repr(e)[:200], flush=True)
            continue
        out[src] = summary(s0, allst, home)
        m = out[src]
        print(f"{src:40s} starts {m['n_starts']:6d}  cm median {m['start_cm']['median']:5.1f} p90 {m['start_cm']['p90']:5.1f}"
              f"  deg median {m['start_deg']['median']:5.1f}  >5cm {m['starts_over_5cm']:.2f} >20cm "
              f"{m['starts_over_20cm']:.2f} >40cm {m['starts_over_40cm']:.2f}  frames>40cm {m['frames_over_40cm']:.2f}",
              flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
