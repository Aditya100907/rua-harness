"""R4 arm 4 (research 411, amended 422): step-done from physical signals, scored offline on --trace traces.

No simulator state goes into any signal (contact flags included). Inputs per env step: hand xyz (world) and gripper
opening, both from the robot's own sensors; per step: the command's grasp/place points as the policy got them (the
pointer's perceived targets). The simulator flag in a trace is read only by `score` (grading).

Signals, one per step type:
- pick-place: the gripper closed on something (opening stayed above `held_min` for `hold` steps after closing, so
  it did not close on nothing), then opened again while the hand was at least `lift_cm` above its height at
  closing time and within `place_cm` of the perceived place point (xy); fires `settle` steps after the opening.
- fixture (open/close door/drawer/rack): the hand came within `near_cm` of the perceived grasp point, then moved
  at least `travel_cm` (straight-line) from where it first got near (the part moving with the hand), then
  settled (path under `settle_cm` over `win` steps).
- knob/button: the hand came within `near_cm` of the perceived target, then settled there (path under
  `settle_cm` over `win` steps) for `dwell` steps in total since first contact.

Threshold rule (fixed in 422 before any number): per step type, on the TUNE half (first 10 scenes per chain) take the setting
with the lowest missed done subject to false done <= 10%; if none meets 10%, the lowest false done. Thresholds are
frozen (written to the log) before the TEST half (last 10 scenes per chain) is scored. Bars apply to the test half only.

    python scripts/r4_physical.py DIR [DIR ...] --tune            # grid on the tune half, prints frozen choice
    python scripts/r4_physical.py DIR [DIR ...] --test FROZEN.json  # score the test half with frozen thresholds
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

from scripts.r4_signals import score, step_type

# Split (fixed after the first read, research 422 intent): per chain, the first 10 traced scenes (sorted seeds) tune,
# the last 10 test. The trace jobs skip seeds, so a fixed seed range (first version: 5000-5009 / 5010-5019) dropped
# about half the traces.
N_TUNE = 10


def split(rows: list[dict]) -> None:
    """Sets r["half"] to "tune" or "test": per chain, the first N_TUNE distinct seeds tune, the rest test."""
    by = defaultdict(set)
    for r in rows:
        by[r["chain"]].add(r["seed"])
    tune = {c: set(sorted(s)[:N_TUNE]) for c, s in by.items()}
    for r in rows:
        r["half"] = "tune" if r["seed"] in tune[r["chain"]] else "test"


def _settled_from(eef: np.ndarray, t0: int, win: int, settle_cm: float) -> int | None:
    seg = np.r_[0.0, np.linalg.norm(np.diff(eef, axis=0), axis=1)] * 100
    cum = np.cumsum(seg)
    for t in range(max(t0, win), len(eef)):
        if cum[t] - cum[t - win] < settle_cm:
            return t
    return None


def pick_place(eef, grip, place, p) -> int | None:
    closed_lvl, open_lvl = p["closed"], p["open"]
    t = 0
    n = len(grip)
    while t < n:
        if grip[t] < open_lvl:                      # closing
            tc = t
            while t < n and grip[t] < open_lvl:
                t += 1
            held = grip[tc:t]
            if len(held) >= p["hold"] and np.median(held) > closed_lvl:   # closed on an object, not on nothing
                z0 = eef[tc, 2]
                if t < n and (eef[t, 2] - z0) * 100 >= p["lift_cm"] and (
                        np.any(np.isnan(place)) or np.linalg.norm(eef[t, :2] - place[:2]) * 100 <= p["place_cm"]):
                    return min(t + p["settle"], n - 1)
        t += 1
    return None


def fixture(eef, grasp, p) -> int | None:
    if np.any(np.isnan(grasp)):
        return None
    d = np.linalg.norm(eef - grasp, axis=1) * 100
    near = np.nonzero(d <= p["near_cm"])[0]
    if not len(near):
        return None
    t0 = near[0]
    moved = np.nonzero(np.linalg.norm(eef[t0:] - eef[t0], axis=1) * 100 >= p["travel_cm"])[0]
    if not len(moved):
        return None
    return _settled_from(eef, t0 + moved[0], p["win"], p["settle_cm"])


def knob(eef, grasp, p) -> int | None:
    if np.any(np.isnan(grasp)):
        return None
    d = np.linalg.norm(eef - grasp, axis=1) * 100
    near = np.nonzero(d <= p["near_cm"])[0]
    if not len(near):
        return None
    t0 = near[0]
    ts = _settled_from(eef, t0, p["win"], p["settle_cm"])
    if ts is None:
        return None
    return max(ts, t0 + p["dwell"]) if t0 + p["dwell"] < len(eef) else None


GRIDS = {
    "pick-place": dict(closed=[0.005, 0.01, 0.02], open=[0.065, 0.075], hold=[10, 30], lift_cm=[0.0, 3.0, 6.0],
                       place_cm=[10.0, 20.0, 1e9], settle=[0, 16]),
    "fixture": dict(near_cm=[8.0, 15.0], travel_cm=[5.0, 10.0, 20.0], win=[16, 32], settle_cm=[0.5, 1.5]),
    "knob/button": dict(near_cm=[5.0, 10.0, 15.0], win=[16, 32], settle_cm=[0.5, 1.5], dwell=[16, 48]),
}
FN = {"pick-place": lambda r, p: pick_place(r["eef"], r["grip"], r["place"], p),
      "fixture": lambda r, p: fixture(r["eef"], r["grasp"], p),
      "knob/button": lambda r, p: knob(r["eef"], r["grasp"], p)}


def load(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "trace_step*.npz"))):
            z = np.load(f, allow_pickle=False)
            if "grasp_cmd" not in z.files:
                raise SystemExit(f"{f}: no grasp_cmd (trace made before the arm-4 logging): rerun the trace")
            m = re.search(r"_([a-z]+)_(\d+)\.npz$", f)
            rows.append({"file": os.path.basename(f), "chain": m.group(1), "seed": int(m.group(2)), "task": str(z["task"]),
                         "type": step_type(str(z["task"])), "eef": z["eef"].astype(float),
                         "grip": z["grip"].astype(float), "flag": z["flag"], "grasp": z["grasp_cmd"].astype(float),
                         "place": z["place_cmd"].astype(float), "oracle": int(z["oracle_targets"])})
    return rows


def evaluate(rows, typ, p) -> dict:
    b = defaultdict(int)
    for r in rows:
        if r["type"] != typ:
            continue
        fire = FN[typ](r, p)
        s = score(r["flag"], fire)
        b["n"] += 1
        b["false_done"] += s["false_done"]
        b["missed_done"] += s["missed_done"]
        b["fired"] += int(fire is not None)
        b["saved"] += (len(r["flag"]) - fire) if fire is not None else 0
        b["steps"] += len(r["flag"])
    return b


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def choose(rows, typ) -> tuple[dict, dict]:
    """422 rule: lowest missed done with false done <= 10%; if none, lowest false done (ties: lower missed)."""
    g = GRIDS[typ]
    best_ok, best_any = None, None
    for vals in itertools.product(*g.values()):
        p = dict(zip(g, vals))
        b = evaluate(rows, typ, p)
        if not b["n"]:
            continue
        fd, md = b["false_done"] / b["n"], b["missed_done"] / b["n"]
        if fd <= 0.10 and (best_ok is None or md < best_ok[0]):
            best_ok = (md, p, b)
        if best_any is None or (fd, md) < best_any[0]:
            best_any = ((fd, md), p, b)
    pick = best_ok if best_ok is not None else best_any
    return pick[1], dict(pick[2], rule="fd<=10%" if best_ok is not None else "lowest fd")


def report(typ, b) -> str:
    n = b["n"]
    fl, fh = wilson(b["false_done"], n)
    ml, mh = wilson(b["missed_done"], n)
    return (f"{typ}: n={n} false done {b['false_done']}/{n} (95% {fl:.0%}-{fh:.0%}) missed done {b['missed_done']}/{n} "
            f"(95% {ml:.0%}-{mh:.0%}) fired {b['fired']} saved {b['saved'] / max(b['steps'], 1):.0%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tune", metavar="OUT_JSON")
    g.add_argument("--test", metavar="FROZEN_JSON")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="CHAIN:SEED",
                    help="test-half scenes to drop (e.g. ones already seen), applied after the split")
    a = ap.parse_args()
    rows = load(a.dirs)
    if any(r["oracle"] for r in rows):
        raise SystemExit("traces with oracle targets: arm 4 must use perceived targets")
    split(rows)
    if a.tune:
        tune = [r for r in rows if r["half"] == "tune"]
        frozen = {}
        for typ in GRIDS:
            p, b = choose(tune, typ)
            frozen[typ] = p
            print("TUNE", report(typ, b), "rule", b["rule"], "params", json.dumps(p))
        json.dump(frozen, open(a.tune, "w"), indent=1)
        print("frozen ->", a.tune)
    else:
        frozen = json.load(open(a.test))
        drop = {(c, int(sd)) for c, sd in (x.split(":") for x in a.exclude)}
        test = [r for r in rows if r["half"] == "test" and (r["chain"], r["seed"]) not in drop]
        print(f"test half: {len({(r['chain'], r['seed']) for r in test})} scenes, excluded {sorted(drop)}")
        for typ, p in frozen.items():
            print("TEST", report(typ, evaluate(test, typ, p)), "bars: false done <= 10%, missed done <= 20%")


if __name__ == "__main__":
    main()
