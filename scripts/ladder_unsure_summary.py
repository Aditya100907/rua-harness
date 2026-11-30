"""Two-step chains with no reset (a), reset only on high seed-ensemble disagreement (b), always reset (c).

policy/ladder.py run with --ens (members: the same recipe at other training seeds), --n-steps 2. Modes:
  (a) gated, (b) gated_home_ifunsure, (c) gated_home, plus alone2 (step 2 alone from the robot's start pose, the
  clean-start reference for disagreement and the step-2-alone rate).

    # calibration seeds: set the per-chain threshold (rule stated before the test: 90th percentile of the
    # disagreement at clean starts, alone2), and show how it splits post-step-1 states
    python scripts/ladder_unsure_summary.py calib results/parts/ladder_unsure_calib_sentence_all18_300k \
        --write-thr policy/ladder_unsure_thr.json
    # test seeds (the gated_home scenes, policy/ladder_test_seeds.json)
    python scripts/ladder_unsure_summary.py test results/parts/ladder_unsure_sentence_all18_300k [--merge]

Shard CSVs: <dir>/<chain>_<mode>_shard*.csv. Per chain and pooled; Wilson 95% intervals.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

CHAINS = ("cab", "fix", "sink")
Q_THR = 0.90          # threshold rule: this quantile of the clean-start disagreement (stated before the test)


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "-"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.1f}% [{100 * max(0, c - h):.1f}, {100 * min(1, c + h):.1f}]"


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",")] if s else []


def flts(s: str) -> list[float | None]:
    return [float(x) if x not in ("", "None") else None for x in s.split(",")] if s else []


def auroc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties half."""
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return float("nan")
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def sign_p(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(d: str) -> dict:
    cells = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(d, "*_shard*.csv"))):
        for r in csv.DictReader(open(f)):
            cells[(r["task"].replace("ladder_", ""), r["mode"])][int(r["seed"])] = r
    return cells


def med(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{np.median(xs):.3f}" if xs else "-"


def clean_dis(rows) -> list[float]:
    """Disagreement at the clean start of step 2 (alone2: step 2 is the only step)."""
    return [flts(r["ens_dis"])[0] for r in rows if r.get("ens_dis")]


def post_dis(rows) -> list[tuple[float, int]]:
    """(disagreement at the start of step 2 before any reset, step-2 outcome) for chains whose step 1 passed."""
    out = []
    for r in rows:
        s, e = ints(r["step_success"]), flts(r.get("ens_dis", ""))
        if len(s) > 1 and s[0] == 1 and len(e) > 1:
            out.append((e[1], s[1]))
    return out


def calib(a) -> None:
    cells = load(a.dir)
    thr = {}
    print(f"threshold rule: {int(100 * Q_THR)}th percentile of the step-2 disagreement at clean starts (alone2)\n")
    print("| chain | clean starts n | clean median (p90) | post-step-1 n | post median | AUROC post vs clean "
          "| post above thr | clean above thr | step 2 after pass (no reset) | AUROC dis for step-2 failure |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    allc, allp = [], []
    for ch in CHAINS:
        al = [r for r in cells.get((ch, "alone2"), {}).values() if r["valid"] == "1"]
        g = [r for r in cells.get((ch, "gated"), {}).values() if r["valid"] == "1"]
        c, p = clean_dis(al), post_dis(g)
        if not c:
            continue
        t = float(np.quantile(c, Q_THR))
        thr[ch] = round(t, 4)
        pv = [x for x, _ in p]
        allc += c; allp += pv
        print(f"| {ch} | {len(c)} | {np.median(c):.3f} ({t:.3f}) | {len(p)} | {med(pv)} | {auroc(pv, c):.2f} "
              f"| {sum(x > t for x in pv)}/{len(pv)} | {sum(x > t for x in c)}/{len(c)} "
              f"| {wilson(sum(o for _, o in p), len(p))} "
              f"| {auroc([x for x, o in p if not o], [x for x, o in p if o]):.2f} |")
    print(f"| pooled | {len(allc)} | {med(allc)} | {len(allp)} | {med(allp)} | {auroc(allp, allc):.2f} | | | | |")
    print("\nthresholds:", json.dumps(thr))
    if a.write_thr:
        Path(a.write_thr).write_text(json.dumps(thr, indent=1) + "\n")
        print("->", a.write_thr)


MODES = {"a": "gated", "b": "gated_home_ifunsure", "c": "gated_home"}


def test(a) -> None:
    cells = load(a.dir)
    seeds_file = json.loads(Path(a.seeds).read_text())
    note = Path(a.dir).name.replace("ladder_", "")
    pooled = defaultdict(lambda: defaultdict(list))
    for ch in CHAINS:
        want = set(seeds_file.get(ch, []))
        present = [cells.get((ch, m), {}) for m in list(MODES.values()) + ["alone2"]]
        if not all(present):
            print(f"\n## {ch}: missing cells", [m for m, p in zip(list(MODES.values()) + ["alone2"], present) if not p])
            continue
        seeds = sorted(want.intersection(*[{s for s, r in p.items() if r["valid"] == "1"} for p in present]))
        print(f"\n## chain {ch}: {len(seeds)} scenes of {len(want)} (seeds valid and present in every cell)")
        rows = {m: [cells[(ch, m)][s] for s in seeds] for m in list(MODES.values()) + ["alone2"]}
        if a.merge:
            for m, rs in rows.items():
                out = Path("results") / f"{dt.date.today()}_policy_only_ladder_{note}_{ch}_{m}.csv"
                w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rs[0]))
                w.writeheader(); w.writerows(rs)
        table(ch, seeds, rows, pooled)
    print("\n## pooled over chains")
    table("pooled", None, None, pooled)


def table(ch, seeds, rows, pooled) -> None:
    if rows is not None:
        al = {int(r["seed"]): ints(r["step_success"])[0] for r in rows["alone2"]}
        acl = clean_dis(rows["alone2"])
        pooled["alone2"]["succ"] += list(al.values()); pooled["alone2"]["dis"] += acl
        for key, m in MODES.items():
            for r in rows[m]:
                s = ints(r["step_success"])
                d = flts(r.get("ens_dis", ""))
                dp = flts(r.get("ens_dis_post", ""))
                rs = ints(r.get("reset", ""))
                hs = ints(r.get("home_steps", ""))
                passed1 = s[0] == 1
                rec = dict(seed=int(r["seed"]), s1=s[0], s2=(s[1] if len(s) > 1 else None),
                           full=int(len(s) > 1 and all(s[:2])), alone=al[int(r["seed"])],
                           d=(d[1] if passed1 and len(d) > 1 else None),
                           dpost=(dp[1] if passed1 and len(dp) > 1 else None),
                           reset=(rs[0] if passed1 and rs else (0 if passed1 else None)),
                           hsteps=(hs[0] if passed1 and hs else (0 if passed1 else None)))
                pooled[key]["rec"].append(rec)
                pooled[key][ch].append(rec)
    keys = list(MODES)
    print("| | (a) no reset | (b) reset if unsure | (c) always reset |")
    print("|---|---|---|---|")
    recs = {k: (pooled[k][ch] if rows is not None else pooled[k]["rec"]) for k in keys}
    alone_s = (list(al.values()) if rows is not None else pooled["alone2"]["succ"])
    line = lambda name, f: print(f"| {name} | " + " | ".join(f(recs[k]) for k in keys) + " |")
    line("step 1", lambda R: wilson(sum(x["s1"] for x in R), len(R)))
    line("step 2 after a passed step 1", lambda R: wilson(sum(x["s2"] for x in R if x["s1"]), sum(x["s1"] for x in R)))
    line("step 2 alone, same scenes as those passes",
         lambda R: wilson(sum(x["alone"] for x in R if x["s1"]), sum(x["s1"] for x in R)))
    line("full 2-step completion", lambda R: wilson(sum(x["full"] for x in R), len(R)))
    line("reset rate (step-2 starts)", lambda R: wilson(sum(x["reset"] for x in R if x["s1"]), sum(x["s1"] for x in R)))
    line("reset steps per step-2 start, mean (median of resets)",
         lambda R: (f"{np.mean([x['hsteps'] for x in R if x['s1']]):.1f} "
                    f"({med([x['hsteps'] for x in R if x['s1'] and x['reset']]).split('.')[0]})")
         if any(x["s1"] for x in R) else "-")
    line("disagreement at step-2 start, median (before reset)", lambda R: med([x["d"] for x in R if x["s1"]]))
    line("disagreement after reset, median", lambda R: med([x["dpost"] for x in R if x["s1"] and x["reset"]]))
    line("AUROC: disagreement before reset predicts step-2 failure",
         lambda R: f"{auroc([x['d'] for x in R if x['s1'] and not x['s2']], [x['d'] for x in R if x['s1'] and x['s2']]):.2f}"
         f" (fail {sum(1 for x in R if x['s1'] and not x['s2'])}, pass {sum(1 for x in R if x['s1'] and x['s2'])})")
    line("AUROC: disagreement after reset predicts step-2 failure",
         lambda R: f"{auroc([x['dpost'] for x in R if x['s1'] and x['reset'] and not x['s2']], [x['dpost'] for x in R if x['s1'] and x['reset'] and x['s2']]):.2f}")
    cl = clean_dis(rows["alone2"]) if rows is not None else pooled["alone2"]["dis"]
    print(f"\nstep 2 alone, all scenes: {wilson(sum(alone_s), len(alone_s))}")
    post = [x["d"] for k in keys for x in recs[k] if x["s1"] and x["d"] is not None]
    print(f"disagreement at clean starts (alone2) median {med(cl)} (n {len(cl)}); right after step 1 (a, b, c pooled) "
          f"median {med(post)} (n {len(post)}); AUROC post vs clean {auroc(post, cl):.2f}")
    # full completion paired by seed, (b) against (a) and (c)
    by = {k: {x["seed"]: x["full"] for x in recs[k]} for k in keys}
    for o in ("a", "c"):
        gain = sum(1 for s, v in by["b"].items() if v and not by[o].get(s, 0))
        lost = sum(1 for s, v in by["b"].items() if not v and by[o].get(s, 0))
        print(f"full completion (b) vs ({o}), paired by scene: (b) gained {gain}, lost {lost}, sign test p = "
              f"{sign_p(gain, lost):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib"); c.add_argument("dir"); c.add_argument("--write-thr", default="")
    t = sub.add_parser("test"); t.add_argument("dir"); t.add_argument("--merge", action="store_true")
    t.add_argument("--seeds", default="policy/ladder_test_seeds.json")
    a = ap.parse_args()
    calib(a) if a.cmd == "calib" else test(a)


if __name__ == "__main__":
    main()
