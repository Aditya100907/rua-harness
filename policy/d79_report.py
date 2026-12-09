"""D79 target-move test report (Adi, Dec 8): does the commanded target steer the hand?

Pairs each shifted episode with the unshifted one on the same seed (RoboCasa) or init (LIBERO). Hand end point =
end-effector position at the first gripper close (gripper command > 0), and for pick-place also at the first open
after that (release). Displacement d = end(shifted) - end(base), horizontal part only. Gain = d . u / |shift|
(1 = follows the command, 0 = ignores it), perpendicular = |d - (d . u) u|. Episodes where either run never closes
are counted, not used for the gain.

  python -m policy.d79_report --robocasa-base <dir> --robocasa-shift <dir> --libero-base <dir> --libero-shift <dir>
dirs: RoboCasa --outdir (traj npz) roots with the CSVs next to them; LIBERO results/parts/libero_<suite>_<note>_task0.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np


def ends(eef: np.ndarray, grip: np.ndarray) -> tuple:
    c = np.flatnonzero(grip > 0)
    if not len(c):
        return None, None
    k = int(c[0])
    o = np.flatnonzero(grip[k:] <= 0)
    return eef[k], (eef[k + int(o[0])] if len(o) else None)


def gain(e_b, e_s, shift) -> tuple:
    u = np.asarray(shift, float)[:2]
    mag = np.linalg.norm(u)
    d = np.asarray(e_s, float)[:2] - np.asarray(e_b, float)[:2]
    along = float(d @ (u / mag))
    return along / mag, float(np.linalg.norm(d - along * u / mag)) * 100


def summarize(pairs: list) -> dict:
    out = {"n_pairs": len(pairs)}
    for k in ("grasp", "release"):
        v = [p[k] for p in pairs if p.get(k) is not None]
        if v:
            g = np.array([x[0] for x in v])
            pp = np.array([x[1] for x in v])
            out[k] = {"n": len(v), "gain_median": round(float(np.median(g)), 2),
                      "gain_iqr": [round(float(np.percentile(g, 25)), 2), round(float(np.percentile(g, 75)), 2)],
                      "perp_cm_median": round(float(np.median(pp)), 1)}
    out["success_base"] = sum(p["succ_b"] for p in pairs)
    out["success_shift"] = sum(p["succ_s"] for p in pairs)
    out["no_close"] = sum(p.get("grasp") is None for p in pairs)
    return out


def robocasa(base: str, shift: str) -> dict:
    """base / shift: eval_array NOTEs (CSVs in results/parts/<NOTE>_<task>/, traj in runs/eval_media/<NOTE>/)."""
    from policy import paths
    parts, media = paths.REPO / "results" / "parts", paths.REPO.parent / "runs" / "eval_media"
    res = {}
    for task in ("PickPlaceCounterToCabinet", "OpenDrawer"):
        csv_s = {int(r["seed"]): r for f in glob.glob(str(parts / f"{shift}_{task}" / "shard*.csv"))
                 for r in csv.DictReader(open(f))}
        csv_b = {int(r["seed"]): r for f in glob.glob(str(parts / f"{base}_{task}" / "shard*.csv"))
                 for r in csv.DictReader(open(f))}
        base_d, shift_d = media / base, media / shift
        pairs = []
        for seed in sorted(set(csv_s) & set(csv_b)):
            i = seed - 1000
            tb = glob.glob(str(base_d / f"**/{task}_ep{i:03d}_traj.npz"), recursive=True)
            ts = glob.glob(str(shift_d / f"**/{task}_ep{i:03d}_traj.npz"), recursive=True)
            if not tb or not ts:
                continue
            B, S = np.load(tb[0]), np.load(ts[0])
            sh = [float(x) for x in csv_s[seed]["grasp_shift_xyz"].split()]
            gb, rb = ends(B["eef"], B["grip_cmd"])
            gs, rs = ends(S["eef"], S["grip_cmd"])
            p = {"seed": seed, "succ_b": int(csv_b[seed]["success"]), "succ_s": int(csv_s[seed]["success"]),
                 "grasp": gain(gb, gs, sh) if gb is not None and gs is not None else None,
                 "release": gain(rb, rs, sh) if (task.startswith("PickPlace") and rb is not None and rs is not None)
                 else None}
            pairs.append(p)
        res[task] = summarize(pairs)
    return res


def libero(base: Path, shift: Path) -> dict:
    """base / shift: one results/parts/libero_<suite>_<note>_task<id> folder each (one task)."""
    rows_s = {int(r["episode"]): r for f in glob.glob(str(shift / "shard*.csv")) for r in csv.DictReader(open(f))}
    rows_b = {int(r["episode"]): r for f in glob.glob(str(base / "shard*.csv")) for r in csv.DictReader(open(f))}
    pairs = []
    for i in sorted(set(rows_s) & set(rows_b)):
        fb = glob.glob(str(base / f"shard*_eef/task*_ep{i:03d}.npz"))
        fs = glob.glob(str(shift / f"shard*_eef/task*_ep{i:03d}.npz"))
        if not fb or not fs:
            continue
        B, S = np.load(fb[0]), np.load(fs[0])
        sh = [float(x) for x in rows_s[i]["grasp_shift_xyz"].split()]
        gb, rb = ends(B["eef"], B["grip"])
        gs, rs = ends(S["eef"], S["grip"])
        pairs.append({"seed": i, "succ_b": int(rows_b[i]["success"]), "succ_s": int(rows_s[i]["success"]),
                      "grasp": gain(gb, gs, sh) if gb is not None and gs is not None else None,
                      "release": gain(rb, rs, sh) if rb is not None and rs is not None else None})
    return summarize(pairs), pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robocasa-base")
    ap.add_argument("--robocasa-shift")
    ap.add_argument("--libero-base", nargs="*", default=[], help="task folders; matched to --libero-shift by order")
    ap.add_argument("--libero-shift", nargs="*", default=[])
    a = ap.parse_args()
    out = {}
    if a.robocasa_base:
        out["robocasa"] = robocasa(a.robocasa_base, a.robocasa_shift)
    if a.libero_base:
        allp = []
        for b, sh in zip(a.libero_base, a.libero_shift):
            summ, pairs = libero(Path(b), Path(sh))
            out[Path(b).name] = summ
            allp += pairs
        if len(a.libero_base) > 1:
            out["libero_pooled"] = summarize(allp)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
