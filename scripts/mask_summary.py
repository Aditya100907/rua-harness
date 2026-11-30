"""Test 3 table: masking on new-style / all-new / target kitchens, with recovery of the gap.

    python scripts/mask_summary.py [results dir]

Reads results/*_policy_only_mask_<cond>_<scenes>_<run>_<Task>.csv (one per task), counts successes per cell with
Wilson 95% intervals and reports recovery = (score - all_new_plain) / (target_plain - all_new_plain), and the same
with new_style_plain as the low end. Plain cells are the reruns on the same scene sets.
"""
from __future__ import annotations

import csv
import glob
import math
import re
import sys
from collections import defaultdict

TASKS = ["PickPlaceCounterToCabinet", "OpenDrawer", "TurnOnMicrowave"]
SCENES = ["target", "new_style", "all_new"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0, c - h), 100 * min(1, c + h))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    cells = defaultdict(dict)          # (cond, run) -> scenes -> task -> rows
    extra = defaultdict(list)
    for f in glob.glob(f"{root}/*_policy_only_mask_*.csv"):
        m = re.search(r"_policy_only_mask_(.+?)_(target|new_style|all_new)_(.+)_(" + "|".join(TASKS) + r")\.csv$", f)
        if not m:
            continue
        cond, sc, run, task = m.groups()
        rows = list(csv.DictReader(open(f)))
        rows = list({int(r["episode"]): r for r in rows}.values())
        cells[(cond, run)].setdefault(sc, {})[task] = rows
        for r in rows:
            if r.get("mask_iou") not in (None, ""):
                extra[(cond, run, sc)].append(float(r["mask_iou"]))
    def pooled(key, sc):
        d = cells.get(key, {}).get(sc, {})
        rows = [r for t in TASKS for r in d.get(t, [])]
        return sum(int(r["success"]) for r in rows), len(rows)
    base_run = "sentence_all18_300k" if ("plain", "sentence_all18_300k") in cells else \
        next((run for cond, run in cells if cond == "plain"), None)      # the unmasked baseline policy
    print("| condition | scenes | drawer | pick-place | microwave | pooled [95% CI] | recovery vs all_new | recovery vs new_style | mask IoU vs oracle |")
    print("|---|---|---|---|---|---|---|---|---|")
    tp = pooled(("plain", base_run), "target") if base_run else (0, 0)
    an = pooled(("plain", base_run), "all_new") if base_run else (0, 0)
    ns = pooled(("plain", base_run), "new_style") if base_run else (0, 0)
    for key in sorted(cells, key=lambda k: (k[1], ["plain", "oracle", "sam3"].index(k[0]) if k[0] in ("plain", "oracle", "sam3") else 9, k[0])):
        for sc in SCENES:
            d = cells[key].get(sc)
            if not d:
                continue
            per = []
            for t in ["OpenDrawer", "PickPlaceCounterToCabinet", "TurnOnMicrowave"]:
                rows = d.get(t, [])
                per.append(f"{sum(int(r['success']) for r in rows)}/{len(rows)}" if rows else "-")
            k, n = pooled(key, sc)
            lo, hi = wilson(k, n)
            def rec(low):
                if not (tp[1] and low[1] and n) or tp[0] / tp[1] == low[0] / low[1]:
                    return ""
                return f"{(k / n - low[0] / low[1]) / (tp[0] / tp[1] - low[0] / low[1]):.2f}"
            ious = extra.get((key[0], key[1], sc))
            print(f"| {key[0]} ({key[1]}) | {sc} | {per[0]} | {per[1]} | {per[2]} | {k}/{n} = {100 * k / max(n, 1):.0f}% "
                  f"[{lo:.0f}, {hi:.0f}] | {rec(an)} | {rec(ns)} | {sum(ious) / len(ious):.2f} |" if ious else
                  f"| {key[0]} ({key[1]}) | {sc} | {per[0]} | {per[1]} | {per[2]} | {k}/{n} = {100 * k / max(n, 1):.0f}% "
                  f"[{lo:.0f}, {hi:.0f}] | {rec(an)} | {rec(ns)} | |")


if __name__ == "__main__":
    main()
