"""Paired comparison of scored runs on the same (task, seed) episodes (orders Dec 18, rule 10).

Counts, 95% Wilson intervals, and an exact McNemar test (two-sided) of run A against each run B on the episodes both
have. Rows are read from results/*_policy_only_<note>_<Task>.csv; duplicate (task, seed) rows keep the first; only
seeds SEED0..SEED0+N-1.

    python scripts/pair_report.py --a mf1a_mfx_r2_full_all18_197337 \
        --b fs_mse_sentence_all18_200000 fs_mse_sentence_all18_seed1_200000 fs_mse_sentence_all18_seed2_200000
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load(note: str, seeds: range, results: Path) -> dict:
    out = {}
    for f in sorted(glob.glob(str(results / f"*_policy_only_{note}_*.csv"))):
        m = re.search(rf"_policy_only_{re.escape(note)}_([A-Za-z]+)\.csv$", f)
        if not m:
            continue
        for r in csv.DictReader(open(f)):
            if r.get("success") not in ("0", "1"):
                continue
            k = (r["task"], int(r["seed"]))
            if k[1] in seeds and k not in out:
                out[k] = int(r["success"])
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired_diff(b: int, c: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """A minus B in points, with the Agresti-Min 95% interval for paired proportions (adds 0.5 to each cell)."""
    if n == 0:
        return (float("nan"),) * 3
    b2, c2, n2 = b + 0.5, c + 0.5, n + 2
    d = (b2 - c2) / n2
    h = z * math.sqrt(b2 + c2 - (b2 - c2) ** 2 / n2) / n2
    return (100 * (b - c) / n, 100 * max(-1.0, d - h), 100 * min(1.0, d + h))


def diff_text(b: int, c: int, n: int) -> str:
    return "A - B {:+.1f} points [{:+.1f}, {:+.1f}]".format(*paired_diff(b, c, n))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--results", default=str(REPO / "results"))
    a = ap.parse_args()
    seeds = range(a.seed0, a.seed0 + a.n)
    R = Path(a.results)
    A = load(a.a, seeds, R)
    Bs = {b: load(b, seeds, R) for b in a.b}
    tasks = sorted({t for t, _ in A})
    names = [a.a] + a.b
    print("| task | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for t in tasks:
        cells = []
        for d in [A] + list(Bs.values()):
            v = [s for (tt, _), s in d.items() if tt == t]
            cells.append(f"{sum(v)}/{len(v)}" if v else "-")
        zeros = " (zero: trace)" if cells[0].startswith("0/") else ""
        print(f"| {t}{zeros} | " + " | ".join(cells) + " |")
    for nm, d in [(a.a, A)] + list(Bs.items()):
        k, n = sum(d.values()), len(d)
        lo, hi = wilson(k, n)
        print(f"{nm}: {k}/{n} = {100 * k / max(1, n):.1f}% [{lo:.1f}, {hi:.1f}]")
    for nm, d in Bs.items():
        common = sorted(set(A) & set(d))
        b = sum(1 for k in common if A[k] == 1 and d[k] == 0)
        c = sum(1 for k in common if A[k] == 0 and d[k] == 1)
        ka, kb = sum(A[k] for k in common), sum(d[k] for k in common)
        print(f"paired vs {nm}: {len(common)} episodes, A {ka} vs B {kb}, A-only {b}, B-only {c}, "
              f"exact McNemar p = {mcnemar(b, c):.4g}, {diff_text(b, c, len(common))}")


if __name__ == "__main__":
    main()
