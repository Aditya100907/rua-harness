"""R4 (research file 411): score step-done signals on recorded step traces against the simulator flag.

Traces come from `python -m policy.full_system_robocasa step --trace` (tuning seeds 2000-2019 only): per env
step the hand xyz, the gripper opening and the simulator's step flag (grading only). A signal fires at the first
step it says "done"; it never reads the flag.

Per step:
- false done: the signal fires while the flag is False at that step;
- missed done: the flag holds for at least MISS_HOLD (20) consecutive steps and the signal has not fired by the
  end of that run of steps;
- saved steps: budget minus the firing step (0 if it never fires), so robot time against the time cap.
Bars (411): false done at most 10% and missed done at most 20% of steps, per step type.

    python scripts/r4_signals.py DIR [DIR ...] --grid      # stopped-moving threshold grid
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import numpy as np

MISS_HOLD = 20
TYPES = {"PickPlace": "pick-place", "CoffeeSetupMug": "pick-place", "Open": "fixture", "Close": "fixture",
         "Turn": "knob/button", "Slide": "fixture"}


def step_type(task: str) -> str:
    for k, v in TYPES.items():
        if task.startswith(k):
            return v
    return "other"


def stopped_moving(eef: np.ndarray, grip: np.ndarray, win: int = 20, eef_cm: float = 0.5, grip_cm: float = 0.1,
                   min_t: int = 0) -> int | None:
    """First env step t (>= max(win, min_t)) at which, over the last `win` steps, the hand moved under eef_cm in
    total path length and the gripper opening changed under grip_cm (max - min). None if it never fires."""
    eef = np.asarray(eef, float)
    grip = np.asarray(grip, float)
    if len(eef) <= win:
        return None
    seg = np.r_[0.0, np.linalg.norm(np.diff(eef, axis=0), axis=1)]
    cum = np.cumsum(seg)
    for t in range(max(win, min_t), len(eef)):
        path = cum[t] - cum[t - win]
        g = grip[t - win:t + 1]
        if path * 100 < eef_cm and (g.max() - g.min()) * 100 < grip_cm:
            return t
    return None


def score(flag: np.ndarray, fire: int | None, hold: int = MISS_HOLD) -> dict:
    """false_done, missed_done (0/1) for one step, from the flag per env step and the signal's firing step."""
    flag = np.asarray(flag, bool)
    false_done = int(fire is not None and not flag[min(fire, len(flag) - 1)])
    missed = 0
    run = 0
    for t, f in enumerate(flag):
        run = run + 1 if f else 0
        if run >= hold and (fire is None or fire > t):
            missed = 1
            break
    return {"false_done": false_done, "missed_done": missed, "flag_ever": int(flag.any())}


def load(dirs: list[str]) -> list[dict]:
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "trace_step*.npz"))):
            z = np.load(f, allow_pickle=False)
            rows.append({"file": os.path.basename(f), "task": str(z["task"]), "eef": z["eef"], "grip": z["grip"],
                         "flag": z["flag"], "budget": int(z["budget"])})
    return rows


def evaluate(rows: list[dict], **kw) -> dict:
    by = defaultdict(lambda: defaultdict(int))
    for r in rows:
        fire = stopped_moving(r["eef"], r["grip"], **kw)
        s = score(r["flag"], fire)
        for typ in (step_type(r["task"]), "all"):
            b = by[typ]
            b["n"] += 1
            b["false_done"] += s["false_done"]
            b["missed_done"] += s["missed_done"]
            b["flag_ever"] += s["flag_ever"]
            b["fired"] += int(fire is not None)
            b["saved"] += (len(r["flag"]) - fire) if fire is not None else 0
            b["steps"] += len(r["flag"])
    return by


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    rows = load(a.dirs)
    print(len(rows), "traced steps")
    grid = ([(w, e, g, m) for w in (10, 20, 40) for e in (0.3, 0.5, 1.0) for g in (0.1, 0.3) for m in (0, 40)]
            if a.grid else [(20, 0.5, 0.1, 0)])
    print("win eef_cm grip_cm min_t | type n false_done missed_done flag_ever fired saved%")
    for w, e, g, m in grid:
        by = evaluate(rows, win=w, eef_cm=e, grip_cm=g, min_t=m)
        for typ, b in sorted(by.items()):
            n = b["n"]
            print(f"{w} {e} {g} {m} | {typ} {n} {b['false_done']}/{n}={b['false_done'] / n:.0%} "
                  f"{b['missed_done']}/{n}={b['missed_done'] / n:.0%} {b['flag_ever']} {b['fired']} "
                  f"{b['saved'] / max(b['steps'], 1):.0%}")


if __name__ == "__main__":
    main()
