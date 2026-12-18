"""T1d retry test readout (Xiatao, Dec 18; bars research file 392/395).

Each failed episode of a scored run was rerun from the same start with policy-noise offsets (retry_array.sbatch).
Per run: per-try success (share of retries that succeed), flip rate (share of failed episodes with at least one success
in its retries), per task. Wilson intervals. With --ref: the same on the reference run, and on the (task, seed) pairs
that failed in both runs (common failures) for a like-for-like view.

    python scripts/retry_report.py --dir $PROJ/t1d/mf1a_retry --ref $PROJ/t1d/sent_s0_200k_retry
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
from collections import defaultdict
from pathlib import Path


def load(d: str) -> dict:
    """(task, seed) -> {offset: success}"""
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
    return f"{100 * p:.1f}% [{100 * (c - h):.1f}, {100 * (c + h):.1f}]"


def summary(name: str, R: dict, keys=None) -> None:
    keys = sorted(R) if keys is None else keys
    tries = [v for k in keys for v in R[k].values()]
    flips = [any(R[k].values()) for k in keys if R[k]]
    full = [k for k in keys if len(R[k]) >= 3]
    print(f"{name}: {len(keys)} failed episodes ({len(full)} with all 3 retries); per-try success "
          f"{sum(tries)}/{len(tries)} = {wilson(sum(tries), len(tries))}; flip (>= 1 of its retries succeeds) "
          f"{sum(flips)}/{len(flips)} = {wilson(sum(flips), len(flips))}")
    by = defaultdict(list)
    for k in keys:
        by[k[0]].append(any(R[k].values()))
    print("   per task flips: " + ", ".join(f"{t} {sum(v)}/{len(v)}" for t, v in sorted(by.items())))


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
        common = sorted(set(A) & set(B))
        print(f"common failures (failed in both runs): {len(common)}")
        summary("  " + Path(a.dir).name + " on common", A, common)
        summary("  " + Path(a.ref).name + " on common", B, common)


if __name__ == "__main__":
    main()
