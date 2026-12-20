"""N3 signal check (orders addendum Dec 20; definitions fixed in research file 405 before any result).

Signal: "fully closed" = finger opening under 0.5 cm on 3 consecutive steps (state log field `opening`, recorded while
the gripper is commanded closed). NOTE: `opening` is the distance between the two pad centres, not the gap: an empty
grip settles at about 0.8 cm, so 0.5 never fires (Dec 20). --open-cm sets another threshold. Truth: "holding" = gripper-target contact (`touch`) and the object at least 1 cm
above its start height (`obj_dz`).
  empty detection: of the times the signal fires (first step of each firing run), the share where the object is not
                   held at that step (the signal is right that the grip is empty)
  false fire:      of the closed periods in which the object is held at some step, the share where the signal fires
                   on a step at which the object is held (bar: at most 10%, i.e. 90% correct)
Per task and pooled. Bar (orders): at least 90% correct both ways.

    python scripts/n3_signal.py --dirs $PROJ/t1d/mf1a_retry2 --tasks PickPlaceCounterToCabinet ...
"""
from __future__ import annotations

import argparse
import glob
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

OPEN_CM, RUN, LIFT_M = 1.0, 3, 0.01        # 405 amendment: <= 1.0 cm (pad-centre distance) for 3 steps


def periods(grip: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of steps with the gripper commanded closed."""
    g = np.asarray(grip) > 0
    out, s = [], None
    for i, v in enumerate(g):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i)); s = None
    if s is not None:
        out.append((s, len(g)))
    return out


def fires(opening: np.ndarray) -> np.ndarray:
    """True at step t when the opening is at most OPEN_CM at t-RUN+1..t (file 405 amendment: at most 1.0 cm)."""
    u = np.nan_to_num(np.asarray(opening, float), nan=np.inf) <= OPEN_CM
    f = np.zeros(len(u), bool)
    for t in range(RUN - 1, len(u)):
        f[t] = u[t - RUN + 1:t + 1].all()
    return f


def episode(a: dict) -> dict:
    held = (np.asarray(a["touch"]) > 0) & (np.nan_to_num(np.asarray(a["obj_dz"], float), nan=-1) >= LIFT_M)
    f = fires(a["opening"])
    onsets = [t for t in range(len(f)) if f[t] and (t == 0 or not f[t - 1])]
    touch = np.asarray(a["touch"]) > 0
    out = {"fire": len(onsets), "fire_empty": sum(not held[t] for t in onsets),
           # stricter "empty" (file 405 amendment): no gripper-target contact during the 3 steps that fire
           "fire_nocontact": sum(not touch[max(0, t - RUN + 1):t + 1].any() for t in onsets),
           "held_periods": 0, "held_false": 0, "held_reach_1cm_3": 0, "held_reach_while_held": 0}
    for s, e in periods(a["grip"]):
        if held[s:e].any():
            out["held_periods"] += 1
            out["held_false"] += int((f[s:e] & held[s:e]).any())
            out["held_reach_1cm_3"] += int(f[s:e].any())                  # fires somewhere in the period
            out["held_reach_while_held"] += int((f[s:e] & held[s:e]).any())
    return out


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "n/a"
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.1f}% [{100 * (c - h):.1f}, {100 * (c + h):.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--open-cm", type=float, default=OPEN_CM, help="threshold on `opening` (pad-centre distance, cm; "
                    "an empty grip settles at about 0.8)")
    a = ap.parse_args()
    globals()["OPEN_CM"] = a.open_cm          # read by fires()
    tot = defaultdict(lambda: defaultdict(int))
    for d in a.dirs:
        for t in a.tasks:
            for f in sorted(glob.glob(str(Path(d) / "**" / f"{t}_ep*_state.npz"), recursive=True)):
                z = np.load(f)
                if "opening" not in z.files:
                    continue
                for k, v in episode({k: z[k] for k in ("touch", "obj_dz", "opening", "grip")}).items():
                    tot[t][k] += v; tot["ALL"][k] += v
                tot[t]["episodes"] += 1; tot["ALL"]["episodes"] += 1
    for t in a.tasks + ["ALL"]:
        s = tot[t]
        print(f"{t}: {s['episodes']} episodes; empty detection (signal fires, object not held) "
              f"{wilson(s['fire_empty'], s['fire'])}; held without the signal firing "
              f"{wilson(s['held_periods'] - s['held_false'], s['held_periods'])}; empty by no contact in the 3 steps "
              f"{wilson(s['fire_nocontact'], s['fire'])}; held periods in which the signal fires at all "
              f"{s['held_reach_1cm_3']}, of them while held {s['held_reach_while_held']}")


if __name__ == "__main__":
    main()
