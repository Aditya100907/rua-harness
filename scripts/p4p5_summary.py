"""PROPOSALS P-4 / P-5 summary: ordinary success, cross-class distractor conflict, point-error curve.

    python scripts/p4p5_summary.py [results_dir] [step]

Per run (the P-2 baseline and the P-4 / P-5 arms): ordinary success on the 3 smoke tasks (the watcher's
final eval), the N1 curve (err0/1/2/5/10 cm, success summed over the 3 tasks), and the N2 distractor test on
PickPlaceCounterToCabinet: the gripper within 5 cm of the commanded distractor ("point") or of the named
target ("name"), and "decided" = either (closer one wins), as in docs/research_journal.md (N2).
"""
import csv
import glob
import sys
from pathlib import Path

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
STEP = sys.argv[2] if len(sys.argv) > 2 else "20000"
RUNS = ["fsc_points_2d_p2", "p4_points_2d_noise0_s0", "p4_points_2d_noise0_s1", "p4_points_2d_noise05_s0",
        "p4_points_2d_noise05_s1", "p5_points_2d_namenoise5_s0", "p5_points_2d_namenoise5_s1"]
TASKS = ["PickPlaceCounterToCabinet", "OpenDrawer", "TurnOnMicrowave"]


def rows(note: str, task: str) -> list[dict]:
    fs = sorted(glob.glob(str(RES / f"*_policy_only_{note}_{task}.csv")))
    return list(csv.DictReader(open(fs[-1]))) if fs else []


def succ(note: str) -> str:
    k = n = 0
    for t in TASKS:
        r = rows(note, t)
        k += sum(int(x["success"]) for x in r); n += len(r)
    return f"{k}/{n}" if n else "-"


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("inf")


print("run | ordinary | err0 | err1 | err2 | err5 | err10 | N2 point | N2 name | N2 decided -> point | N2 success")
for run in RUNS:
    base = f"{run}_{STEP}"
    cells = [succ(base)] + [succ(f"{base}_err{e}cm") for e in (0, 1, 2, 5, 10)]
    d = rows(f"{base}_distractor", "PickPlaceCounterToCabinet")
    pt = nm = 0
    for x in d:
        c, t = f(x.get("min_dist_cmd_cm")), f(x.get("min_dist_true_cm"))
        if min(c, t) <= 5:
            pt += c < t; nm += t <= c
    n = len(d)
    dec = pt + nm
    cells += [f"{pt}/{n}" if n else "-", f"{nm}/{n}" if n else "-", f"{pt}/{dec}" if dec else "-",
              f"{sum(int(x['success']) for x in d)}/{n}" if n else "-"]
    print(run, "|", " | ".join(cells))
