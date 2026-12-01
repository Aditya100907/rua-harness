"""Summarize policy/predrive_eval.py runs (standing orders "Framing", test 2).

    python scripts/predrive_summary.py results/parts/predrive_sentence_all18_300k [--merge]

Per scene set and mode: success per task and pooled (Wilson 95%), recovery of the gap
(score - all_new plain) / (target plain - all_new plain) and the same with new_layout plain as the low end,
goal error of the seen goal against the oracle goal (cm, deg), drive steps, search, and the fixture offset
(forward/left m, yaw deg; simulator, grading only) before and after the drive.
With --merge, writes results/<date>_policy_only_predrive_<note>_<scenes>_<mode>.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import math
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

TASKS = ["OpenDrawer", "PickPlaceCounterToCabinet", "TurnOnMicrowave"]
SCENES = ["target", "new_layout", "all_new"]
MODES = ["plain", "seen", "oracle"]


def wilson(k, n, z=1.96):
    if n == 0:
        return "-"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.0f}% [{100 * max(0, c - h):.0f}, {100 * min(1, c + h):.0f}]"


def fl(rows, k):
    out = []
    for r in rows:
        try:
            out.append(float(r.get(k, "")))
        except ValueError:
            pass
    return out


def med(xs):
    return f"{st.median(xs):.1f}" if xs else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    cells = defaultdict(dict)
    for f in glob.glob(os.path.join(a.dir, "*_shard*.csv")):
        sc, mode = None, None
        for r in csv.DictReader(open(f)):
            sc, mode = r["scenes"], r["mode"]
            cells[(sc, mode, r["task"])][int(r["seed"])] = r
    rate = {}
    print("| scenes | mode | " + " | ".join(TASKS) + " | pooled | recovery vs all_new plain | vs new_layout plain |")
    print("|---|---|" + "---|" * (len(TASKS) + 3))
    for sc in SCENES:
        for m in MODES:
            if not any((sc, m, t) in cells for t in TASKS):
                continue
            ks = [sum(int(r["success"]) for r in cells[(sc, m, t)].values()) for t in TASKS]
            ns = [len(cells[(sc, m, t)]) for t in TASKS]
            rate[(sc, m)] = (sum(ks), sum(ns))
    for sc in SCENES:
        for m in MODES:
            if (sc, m) not in rate:
                continue
            k, n = rate[(sc, m)]
            rec = []
            for lo in ("all_new", "new_layout"):
                if (lo, "plain") in rate and ("target", "plain") in rate:
                    lo_r = rate[(lo, "plain")][0] / max(rate[(lo, "plain")][1], 1)
                    hi_r = rate[("target", "plain")][0] / max(rate[("target", "plain")][1], 1)
                    rec.append(f"{(k / n - lo_r) / (hi_r - lo_r):.2f}" if hi_r != lo_r and n else "-")
                else:
                    rec.append("-")
            per = [wilson(sum(int(r["success"]) for r in cells[(sc, m, t)].values()), len(cells[(sc, m, t)]))
                   for t in TASKS]
            print(f"| {sc} | {m} | " + " | ".join(per) + f" | {wilson(k, n)} | {rec[0]} | {rec[1]} |")
    print("\n| scenes | mode | task | n | pre steps median | search (n searched) | goal err vs oracle cm / deg median "
          "| within 10 cm and 10 deg | oracle goal dist at reset cm median | offset before -> after (median) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for sc in SCENES:
        for m in MODES:
            for t in TASKS:
                rows = list(cells.get((sc, m, t), {}).values())
                if not rows:
                    continue
                ge, gd = fl(rows, "goal_err_cm"), fl(rows, "goal_err_deg")
                within = sum(1 for r in rows if r.get("goal_err_cm") not in ("", None) and
                             float(r["goal_err_cm"]) <= 10 and float(r["goal_err_deg"]) <= 10)
                ss = fl(rows, "search_steps")

                def moff(k):
                    xs = [r[k].split("/") for r in rows if r.get(k) and r[k] != "-"]
                    if not xs:
                        return "-"
                    return "/".join(f"{st.median(float(x[i]) for x in xs):.2f}" for i in range(3))
                print(f"| {sc} | {m} | {t} | {len(rows)} | {med(fl(rows, 'pre_steps'))} | {med(ss)} "
                      f"({sum(1 for x in ss if x > 0)}) | {med(ge)} / {med(gd)} | {within}/{len(ge)} "
                      f"| {med(fl(rows, 'oracle_goal_dist_cm'))} | {moff('off_before')} -> {moff('off_after')} |")
    if a.merge:
        note = Path(a.dir).name.replace("predrive_", "")
        for sc in SCENES:
            for m in MODES:
                rows = [r for t in TASKS for _, r in sorted(cells.get((sc, m, t), {}).items())]
                if rows:
                    out = Path("results") / f"{dt.date.today()}_policy_only_predrive_{note}_{sc}_{m}.csv"
                    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0]))
                    w.writeheader(); w.writerows(rows)
                    print("->", out)


if __name__ == "__main__":
    main()
