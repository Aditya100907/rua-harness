"""Pre-call search table (policy/presearch.py): success per scene set and arm, recovery of the all-new to target gap,
search steps, and whether ensemble disagreement predicts failure (AUROC).

    python scripts/presearch_summary.py results/parts/presearch_sentence_all18_300k [--merge]

--merge writes one CSV per (scenes, mode, pick) to results/<date>_presearch_<scenes>_<mode>_<pick>.csv.
Recovery = (score - plain_all_new) / (target_plain - plain_all_new), pooled over the 3 tasks, with the plain
baseline rerun here on the same scene set; target_plain is this run's own plain target cell.
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TASKS = ["OpenDrawer", "PickPlaceCounterToCabinet", "TurnOnMicrowave"]
SHORT = {"OpenDrawer": "drawer", "PickPlaceCounterToCabinet": "pick", "TurnOnMicrowave": "micro"}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def load(d: str) -> dict:
    cells = defaultdict(dict)
    for fn in sorted(glob.glob(f"{d}/*_shard*.csv")):
        for r in csv.DictReader(open(fn)):
            cells[(r["scenes"], r["mode"], r["pick"])][(r["task"], int(r["episode"]))] = r
    return cells


def main() -> None:
    d = sys.argv[1]
    cells = load(d)
    if "--merge" in sys.argv:
        for (sc, mode, pick), rows in cells.items():
            out = REPO / "results" / f"{dt.date.today()}_presearch_{sc}_{mode}{'' if mode == 'plain' else '_' + pick}.csv"
            rs = sorted(rows.values(), key=lambda r: (r["task"], int(r["episode"])))
            w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
            print("wrote", out.relative_to(REPO), len(rs))

    def pooled(sc, mode, pick):
        rows = cells.get((sc, mode, pick), {})
        return sum(int(r["success"]) for r in rows.values()), len(rows)
    base_all = pooled("all_new", "plain", "min")
    base_tgt = pooled("target", "plain", "min")
    gap = None
    if base_all[1] and base_tgt[1]:
        gap = (base_all[0] / base_all[1], base_tgt[0] / base_tgt[1])
    print("| scenes | arm | " + " | ".join(SHORT[t] for t in TASKS) +
          " | pooled [95% CI] | recovery | search steps (median) | changed start (of n) |")
    print("|---|---|" + "---|" * len(TASKS) + "---|---|---|---|")
    order = [("plain", "min"), ("phrase", "min"), ("phrase", "rand"), ("base", "min"), ("base", "rand"),
             ("arm", "min"), ("arm", "rand"), ("combo", "min"), ("combo", "rand")]
    for sc in ("all_new", "target"):
        for mode, pick in order:
            rows = cells.get((sc, mode, pick))
            if not rows:
                continue
            per = []
            for t in TASKS:
                rs = [r for (tt, _), r in rows.items() if tt == t]
                per.append(f"{sum(int(r['success']) for r in rs)}/{len(rs)}")
            k, n = pooled(sc, mode, pick)
            lo, hi = wilson(k, n)
            rec = ""
            if gap and sc == "all_new" and gap[1] > gap[0]:
                rec = f"{(k / n - gap[0]) / (gap[1] - gap[0]):+.2f}"
            ss = [int(r["search_steps"] or 0) for r in rows.values()]
            ch = sum(1 for r in rows.values() if any((r.get(f"{s}_k") or "0") not in ("", "0")
                                                    for s in ("phrase", "base", "arm")))
            arm = "plain (no search)" if mode == "plain" else f"{mode} {'lowest disagreement' if pick == 'min' else 'random pick'}"
            print(f"| {sc} | {arm} | " + " | ".join(per) + f" | {k}/{n} = {100 * k / n:.0f}% [{lo:.0f}, {hi:.0f}] | "
                  f"{rec} | {int(np.median(ss))} | {ch if mode != 'plain' else '-'} |")
    print("\nAUROC: disagreement (higher) predicts failure. dis0 = at the stock start; dis_handoff = where the policy took over.")
    print("| scenes | arm | n fail / n | AUROC dis0 | AUROC dis_handoff | median dis0 ok / fail |")
    print("|---|---|---|---|---|---|")
    for sc in ("all_new", "target"):
        for mode, pick in order:
            rows = list((cells.get((sc, mode, pick)) or {}).values())
            if not rows:
                continue
            fail = [r for r in rows if r["success"] == "0"]
            ok = [r for r in rows if r["success"] == "1"]
            a0 = auroc([float(r["dis0"]) for r in fail], [float(r["dis0"]) for r in ok])
            ah = auroc([float(r["dis_handoff"]) for r in fail], [float(r["dis_handoff"]) for r in ok])
            print(f"| {sc} | {mode} {pick} | {len(fail)}/{len(rows)} | {a0:.2f} | {ah:.2f} | "
                  f"{np.median([float(r['dis0']) for r in ok]) if ok else float('nan'):.3f} / "
                  f"{np.median([float(r['dis0']) for r in fail]) if fail else float('nan'):.3f} |")
    # pooled over plain cells of both scene sets, per task (does disagreement track the new-kitchen drop?)
    print("\nPer task AUROC of dis0, plain cells of both scene sets pooled:")
    for t in TASKS:
        rows = [r for sc in ("all_new", "target") for (tt, _), r in (cells.get((sc, "plain", "min")) or {}).items()
                if tt == t]
        fail = [float(r["dis0"]) for r in rows if r["success"] == "0"]
        ok = [float(r["dis0"]) for r in rows if r["success"] == "1"]
        print(f"  {t}: AUROC {auroc(fail, ok):.2f} (fail {len(fail)}, ok {len(ok)})")
    for sc in ("all_new", "target"):
        rows = list((cells.get((sc, "plain", "min")) or {}).values())
        if rows:
            print(f"  median dis0 on {sc}: {np.median([float(r['dis0']) for r in rows]):.3f}")
    # within a tour: does the lowest-disagreement candidate differ from the stock start, and by how much
    print("\nPaired by episode (same seed): lowest disagreement vs random pick, and vs plain (gained / lost)")
    for sc in ("all_new", "target"):
        for mode in ("phrase", "base", "arm", "combo"):
            mn, rd, pl = (cells.get((sc, mode, "min")) or {}), (cells.get((sc, mode, "rand")) or {}), \
                (cells.get((sc, "plain", "min")) or {})
            for name, other in (("random", rd), ("plain", pl)):
                ks = set(mn) & set(other)
                if ks:
                    g = sum(1 for k in ks if mn[k]["success"] == "1" and other[k]["success"] == "0")
                    l = sum(1 for k in ks if mn[k]["success"] == "0" and other[k]["success"] == "1")
                    print(f"  {sc} {mode} min vs {name}: +{g} / -{l} (n {len(ks)})")
    print("\nTour spread (min-pick cells): median of (tour-start score - chosen score) / tour-start score "
          "(tour start = dis_open after the gripper-open hold, else dis0)")
    for sc in ("all_new", "target"):
        for mode in ("phrase", "base", "arm", "combo"):
            rows = list((cells.get((sc, mode, "min")) or {}).values())
            if not rows:
                continue
            ref = [float(r.get("dis_open") or r["dis0"]) for r in rows]
            red = [(a - float(r["dis_handoff"])) / max(1e-9, a) for a, r in zip(ref, rows)]
            print(f"  {sc} {mode}: {np.median(red):+.2f} (n {len(rows)})")


if __name__ == "__main__":
    main()
