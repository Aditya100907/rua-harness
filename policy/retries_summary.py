"""Summaries for policy/retries.py and policy/seam.py CSVs (items 1, B3, 4, 5).

    python -m policy.retries_summary retries results/2026-11-29_policy_only_oracle_retries_all18.csv
    python -m policy.retries_summary seam results/2026-11-29_policy_only_seam_factor.csv
"""
from __future__ import annotations

import collections
import csv
import sys

CONDS = ["try1_third", "here_H", "home_H", "jitter_H", "here_3H", "home_3H", "jitter_3H"]


def retries(path: str, max_seed: int = 1049) -> None:
    rows = [r for r in csv.DictReader(open(path)) if int(r["seed"]) <= max_seed]
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[r["task"]][r["condition"]].append(int(r["success"]))
    print("task".ljust(28) + " ".join(c.rjust(10) for c in CONDS))
    tot = collections.Counter()
    n = collections.Counter()
    for t in sorted(by):
        cells = []
        for c in CONDS:
            v = by[t][c]
            tot[c] += sum(v)
            n[c] += len(v)
            cells.append(f"{sum(v)}/{len(v)}".rjust(10))
        print(t.ljust(28) + " ".join(cells))
    print("ALL".ljust(28) + " ".join(f"{tot[c]}/{n[c]}".rjust(10) for c in CONDS))
    print("ALL %".ljust(28) + " ".join(f"{100 * tot[c] / max(n[c], 1):.1f}".rjust(10) for c in CONDS))
    # which try succeeded, home steps
    for c in ("home_H", "jitter_H", "home_3H", "jitter_3H"):
        k = collections.Counter(r["success_try"] or "fail" for r in rows if r["condition"] == c)
        hs = [float(r["home_err_cm"]) for r in rows if r["condition"] == c and r.get("home_err_cm")]
        print(c, dict(k), f"home_err_cm median {sorted(hs)[len(hs) // 2] if hs else ''}")


def finish_job(path: str) -> None:
    """Item 4: OpenDrawer / OpenCabinet failures at H that were partly open (open fraction at H in [0.05, thr)).
    Re-call outcomes come from the 3H branches, which start at H: one re-call = success by 2H."""
    rows = list(csv.DictReader(open(path)))
    for task, thr in (("OpenDrawer", 0.95), ("OpenCabinet", 0.90)):
        here = {r["seed"]: r for r in rows if r["task"] == task and r["condition"] == "here_H"}
        fail = {s: r for s, r in here.items() if r["success"] == "0" and r["door_at_H"] != ""}
        part = [s for s, r in fail.items() if 0.05 <= float(r["door_at_H"]) < thr]
        none = [s for s, r in fail.items() if float(r["door_at_H"]) < 0.05]
        print(f"{task}: {len(here)} episodes, {sum(r['success'] == '1' for r in here.values())} open by H, "
              f"{len(part)} partly open at H, {len(none)} below 0.05")
        for v in ("here", "home", "jitter"):
            rr = {r["seed"]: r for r in rows if r["task"] == task and r["condition"] == f"{v}_3H"}
            H = {s: int(here[s]["steps"]) for s in fail}
            one = sum(1 for s in part if rr[s]["success"] == "1" and int(rr[s]["steps"]) <= 2 * H[s])
            ok = sum(1 for s in part if rr[s]["success"] == "1")
            oknone = sum(1 for s in none if rr[s]["success"] == "1")
            print(f"  re-call {v}: partly-open cases fully open after one re-call {one}/{len(part)}, "
                  f"after two {ok}/{len(part)}; below-0.05 cases {oknone}/{len(none)}")


def seam(path: str) -> None:
    rows = list(csv.DictReader(open(path)))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["task"], int(r["k"]), r["flag"])].append(r)
    print("task k flag | demo-start | own-start all | own-start given prev ok | seam")
    for (t, k, fl), rs in sorted(by.items()):
        pre = sum(int(r["flag_before"]) for r in rs if r["start"] == "demo")
        rs = [r for r in rs if r["flag_before"] != "1"]          # stage already true at its start: no test
        a = [int(r["success"]) for r in rs if r["start"] == "demo"]
        b = [r for r in rs if r["start"] == "own"]
        bok = [int(r["success"]) for r in b if r["prev_flag"] == "1"]
        pa = sum(a) / len(a) if a else float("nan")
        pb = sum(bok) / len(bok) if bok else float("nan")
        sf = pb / pa if bok and pa > 0 else float("nan")
        print(f"{t} {k} {fl} | {sum(a)}/{len(a)} (true at start, excluded: {pre}) | "
              f"{sum(int(r['success']) for r in b)}/{len(b)} | {sum(bok)}/{len(bok)} | {sf:.2f}")


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "retries":
        retries(path)
        finish_job(path)
    else:
        seam(path)
