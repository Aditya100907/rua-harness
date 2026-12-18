"""T1d retry test readout (Xiatao, Dec 18; design research file 397).

retry_array.sbatch reruns a scored run's failed episodes on one node: offset 0 (same policy noise as the original),
then offsets 1-3 only on the episodes that failed again at offset 0.
  hardware floor = share of original failures that succeed at offset 0 (only the CPU differs from the original)
  failures       = episodes that failed at offset 0 on that node
  retry rate     = share of those failures where at least one of offsets 1-3 succeeds; per-try success too
With --ref: the same for the reference run, and both on the failures they share.

    python scripts/retry_report.py --dir $PROJ/t1d/mf1a_retry2 --ref $PROJ/t1d/sent_s0_200k_retry2
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
from collections import defaultdict
from pathlib import Path


def load(d: str) -> dict:
    """(task, seed) -> {offset: success}; files moved aside after a CPU change (moved_*) are not read"""
    out = defaultdict(dict)
    for f in glob.glob(str(Path(d) / "*_k*_shard*.csv")):
        k = int(Path(f).stem.split("_k")[-1].split("_")[0])
        for r in csv.DictReader(open(f)):
            if r.get("success") in ("0", "1"):
                out[(r["task"], int(r["seed"]))].setdefault(k, int(r["success"]))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "n/a"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.1f}% [{100 * (c - h):.1f}, {100 * (c + h):.1f}]"


def failures(R: dict) -> list:
    return sorted(k for k, v in R.items() if v.get(0) == 0)


def summary(name: str, R: dict, keys=None) -> None:
    base = [k for k in R if 0 in R[k]]
    if keys is None:
        print(f"{name}: hardware floor (original failures that succeed at offset 0) "
              f"{wilson(sum(R[k][0] for k in base), len(base))}")
        keys = failures(R)
    full = [k for k in keys if all(j in R[k] for j in (1, 2, 3))]
    tries = [R[k][j] for k in keys for j in (1, 2, 3) if j in R[k]]
    flips = [any(R[k].get(j, 0) for j in (1, 2, 3)) for k in full]
    print(f"  {name}: {len(keys)} offset-0 failures, {len(full)} with offsets 1-3; retry rate (>= 1 of 3 succeeds) "
          f"{wilson(sum(flips), len(flips))}; per-try {wilson(sum(tries), len(tries))}")
    by = defaultdict(list)
    for k, f in zip(full, flips):
        by[k[0]].append(f)
    print("    per task: " + ", ".join(f"{t} {sum(v)}/{len(v)}" for t, v in sorted(by.items())))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref", default=None)
    a = ap.parse_args()
    A = load(a.dir)
    summary(Path(a.dir).name, A)
    if a.ref:
        B = load(a.ref)
        summary(Path(a.ref).name, B)
        common = sorted(set(failures(A)) & set(failures(B)))
        print(f"failures shared by both runs: {len(common)}")
        summary(Path(a.dir).name + " on shared", A, common)
        summary(Path(a.ref).name + " on shared", B, common)


if __name__ == "__main__":
    main()
