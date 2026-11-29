"""Summarize easy-ladder runs (policy/ladder.py): per-step success, rungs, seam factors, start-state shift.

    python scripts/ladder_summary.py results/parts/ladder_sentence_all18_300k [--n 50] [--merge]

Scenes: per chain, the first N seeds that are valid in every cell present (validity depends on the seed only).
Seam factor for step k: P(k passes | k-1 passed, gated) / P(k alone). With --merge, writes one CSV per chain
and mode to results/<date>_policy_only_ladder_<note>_<chain>_<mode>.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import math
import os
from collections import defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "-"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.0f}% [{100 * max(0, c - h):.0f}, {100 * min(1, c + h):.0f}]"


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",")] if s else []


def floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",")] if s else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    cells = defaultdict(dict)                    # (chain, mode) -> seed -> row
    for f in sorted(glob.glob(os.path.join(a.dir, "*_shard*.csv"))):
        for r in csv.DictReader(open(f)):
            cells[(r["task"].replace("ladder_", ""), r["mode"])][int(r["seed"])] = r
    note = Path(a.dir).name.replace("ladder_", "")
    for chain in sorted({c for c, _ in cells}):
        modes = {m: cells[(chain, m)] for c, m in cells if c == chain}
        valid_sets = [{s for s, r in rows.items() if r["valid"] == "1"} for rows in modes.values()]
        invalid = set().union(*[{s for s, r in rows.items() if r["valid"] == "0"} for rows in modes.values()])
        seeds = sorted(set.intersection(*valid_sets) - invalid)[:a.n]
        print(f"\n## chain {chain}: {len(seeds)} scenes (seeds {seeds[0] if seeds else '-'}..{seeds[-1] if seeds else '-'})")
        any_row = next(iter(modes.values()))[seeds[0]] if seeds else {}
        print("sentences:", any_row.get("instruction", ""))
        res = {}
        for m, rows in sorted(modes.items()):
            rs = [rows[s] for s in seeds if s in rows]
            res[m] = rs
            if a.merge and rs:
                out = Path("results") / f"{dt.date.today()}_policy_only_ladder_{note}_{chain}_{m}.csv"
                w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rs[0]))
                w.writeheader(); w.writerows(rs)
        ns = int(any_row.get("n_steps", 3) or 3)
        alone = {}
        for k in range(ns):
            rs = res.get(f"alone{k + 1}", [])
            alone[k] = (sum(ints(r["step_success"])[0] for r in rs), len(rs))
        print("\n| step | alone (step k only) | gated P(k given k-1 passed) | seam factor | gated rung (k steps all pass) "
              "| blind P(k at end) | blind P(k given k-1 passed) | blind P(k given k-1 failed) | blind rung |")
        print("|---|---|---|---|---|---|---|---|---|")
        g, b = res.get("gated", []), res.get("blind", [])
        for k in range(ns):
            gk = [ints(r["step_success"]) for r in g]
            reach = [x for x in gk if len(x) > k]                  # chains that got to step k
            ok_k = sum(x[k] for x in reach)
            rung = sum(1 for x in gk if len(x) > k and all(x[:k + 1]))
            bk = [ints(r["step_success"]) for r in b]
            b_at = sum(x[k] for x in bk if len(x) > k)
            b_prev_ok = [x for x in bk if len(x) > k and (k == 0 or x[k - 1])]
            b_prev_no = [x for x in bk if len(x) > k and k > 0 and not x[k - 1]]
            b_rung = sum(1 for x in bk if len(x) > k and all(x[:k + 1]))
            ak, an = alone[k]
            pk = ok_k / len(reach) if reach else float("nan")
            seam = pk / (ak / an) if an and ak else float("nan")
            print(f"| {k + 1} | {wilson(ak, an)} | {wilson(ok_k, len(reach))} | {seam:.2f} | {wilson(rung, len(gk))} "
                  f"| {wilson(b_at, len(bk))} | {wilson(sum(x[k] for x in b_prev_ok), len(b_prev_ok))} "
                  f"| {wilson(sum(x[k] for x in b_prev_no), len(b_prev_no)) if k else '-'} | {wilson(b_rung, len(bk))} |")
        # start-state shift at the start of each later step (gated), split by that step's outcome
        print("\nstart-state shift at step start (gated, chains that reached the step): mean eef offset m / base m / yaw deg")
        for k in range(1, ns):
            for outcome in (1, 0):
                xs = [r for r in g if len(ints(r["step_success"])) > k and ints(r["step_success"])[k] == outcome]
                if xs:
                    e = sum(floats(r["shift_eef_m"])[k] for r in xs) / len(xs)
                    bm = sum(floats(r["shift_base_m"])[k] for r in xs) / len(xs)
                    y = sum(floats(r["shift_yaw_deg"])[k] for r in xs) / len(xs)
                    print(f"  step {k + 1} {'pass' if outcome else 'fail'} (n={len(xs)}): eef {e:.3f}  base {bm:.3f}  yaw {y:.1f}")


if __name__ == "__main__":
    main()
