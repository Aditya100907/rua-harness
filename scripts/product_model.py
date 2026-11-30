"""D2 product-model check (research C21-2): does a chain's all-step success follow from per-step rates?
For each ladder mode M and chain, on M's own valid scenes: p1_M = step-1 rate, c2 = P(step 2 | step 1 passed),
c3 = P(step 3 | step 2 passed). Steps alone (alone1/2/3 of the base 300k run): a1, a2, a3.
Predictions of all-3 counts (summed over chains), compared with the observed count:
  indep : N * a1 * a2 * a3            (no seam loss at all)
  seam2 : N * p1_M * c2 * (c2/a2 * a3) (step 3 loses as much, relative to alone, as step 2 does)
The chain-rule product p1_M * c2 * c3 equals observed by construction, so it is not reported.
Usage: python scripts/product_model.py results/parts"""
import csv, glob, sys, collections
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/parts")
rows = collections.defaultdict(list)          # (dir, chain, mode) -> list of step_success lists
for f in glob.glob(str(root / "ladder_*" / "*.csv")):
    d = Path(f).parent.name
    for r in csv.DictReader(open(f)):
        if r.get("valid") != "1" or not r.get("mode"):
            continue
        ss = [int(x) for x in (r.get("step_success") or "").split(",") if x != ""]
        rows[(d, r["task"].replace("ladder_", ""), r["mode"])].append(ss)

alone = {}
for ch in ("cab", "fix", "sink"):
    for k in (1, 2, 3):
        v = rows.get(("ladder_sentence_all18_300k", ch, f"alone{k}"), [])
        alone[(ch, k)] = sum(s[0] for s in v if s) / max(1, len(v))

print(f"{'run':40s} {'mode':26s} {'N':>4s} {'obs':>4s} {'indep':>6s} {'seam2':>6s}  step2|1   step3|2")
for (d, mode) in sorted({(d, m) for d, _, m in rows}):
    if mode.startswith("alone") or mode == "blind" or "probe" in d or "smoke" in d or d == "ladder_test":
        continue
    N = obs = 0; pi = ps = 0.0; n21 = k21 = n32 = k32 = 0
    for ch in ("cab", "fix", "sink"):
        v = rows.get((d, ch, mode), [])
        if not v or len(v[0]) == 0:
            continue
        n = len(v); N += n
        p1 = sum(s[0] for s in v) / n
        a = [s for s in v if s and s[0]]
        c2 = sum(len(s) > 1 and s[1] for s in a) / max(1, len(a))
        b = [s for s in v if len(s) > 1 and s[1]]
        n21 += len(a); k21 += sum(len(s) > 1 and s[1] for s in a)
        n32 += len(b); k32 += sum(len(s) > 2 and s[2] for s in b)
        obs += sum(len(s) == 3 and all(s) for s in v)
        a1, a2, a3 = alone[(ch, 1)], alone[(ch, 2)], alone[(ch, 3)]
        pi += n * a1 * a2 * a3
        ps += n * p1 * c2 * (min(1.0, c2 / a2) if a2 else 0) * a3
    if N:
        print(f"{d:40s} {mode:26s} {N:4d} {obs:4d} {pi:6.1f} {ps:6.1f}  {k21:3d}/{n21:<4d} {k32:3d}/{n32:<4d}")
print("alone rates (base 300k):", {f"{c}{k}": round(v, 2) for (c, k), v in alone.items()})
