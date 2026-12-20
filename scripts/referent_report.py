"""Referent test readout (eval --distractor --referent-clean): does the hand go to the pointed object?

Valid episodes: the referent was scored and was not already done at reset; with --surface, only referents on that
surface (the text "from counter" is true only there). Reports, per run and task: hand within 5 cm of the pointed
point, success on the pointed object (--referent-clean scores the success column on it; success_on_target is the
original object), no close, and the went_to split (the closer of the two objects within 5 cm); and run A against run B on the seeds valid in both (exact McNemar).

    python scripts/referent_report.py --a t3b_twin_referent_clean_20k --b t3b_base_referent_clean_20k
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_report import REPO, diff_text, mcnemar, wilson  # noqa: E402

SURFACE = {"PickPlaceCounterToCabinet": "counter"}


def load(note: str, task: str, results: Path) -> dict:
    """seed -> row, from the part files (also readable while a job runs); the last row of a seed wins."""
    out = {}
    for f in sorted(glob.glob(str(results / "parts" / f"{note}_{task}" / "shard*.csv"))):
        for r in csv.DictReader(open(f)):
            if r["task"] == task and r.get("success") in ("0", "1"):
                out[int(r["seed"])] = r
    return out


def valid(r: dict, task: str) -> bool:
    s = SURFACE.get(task)
    return r["referent_scored"] == "1" and r["referent_done_at_reset"] != "1" and (s is None or s in r["referent"])


def measures(r: dict, cm: float = 5.0) -> dict:
    d = r["min_dist_cmd_cm"]
    return {"near": int(d != "" and float(d) <= cm), "success": int(r["success"]),
            "no_close": int(r["first_close_step"] in ("", "-1"))}


def line(name: str, rows: list) -> str:
    n, p = len(rows), []
    for k in ("near", "success", "no_close"):
        v = sum(measures(r)[k] for r in rows)
        p.append(f"{k} {v}/{n} = {100 * v / max(n, 1):.0f}% [{wilson(v, n)[0]:.0f}, {wilson(v, n)[1]:.0f}]")
    w = Counter(r.get("went_to") or "blank" for r in rows)
    p.append("went_to " + ", ".join(f"{k} {w.pop(k, 0)}" for k in ("referent", "target", "neither"))
             + "".join(f", {k} {v}" for k, v in sorted(w.items())))
    return f"{name}: " + "; ".join(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", default=None)
    ap.add_argument("--tasks", nargs="+", default=["PickPlaceCounterToCabinet", "OpenDrawer"])
    ap.add_argument("--results", default=str(REPO / "results"))
    a = ap.parse_args()
    for t in a.tasks:
        R = {n: load(n, t, Path(a.results)) for n in (a.a, a.b) if n}
        V = {n: {s: r for s, r in q.items() if valid(r, t)} for n, q in R.items()}
        print(f"## {t}")
        for n in R:
            print(line(f"{n} ({len(R[n])} rows, {len(V[n])} valid)", list(V[n].values())))
        if a.b:
            both = sorted(set(V[a.a]) & set(V[a.b]))
            for k in ("near", "success"):
                x = [(measures(V[a.a][s])[k], measures(V[a.b][s])[k]) for s in both]
                b, c = sum(p > q for p, q in x), sum(p < q for p, q in x)
                print(f"paired {k}: {len(both)} seeds, A {sum(p for p, _ in x)} vs B {sum(q for _, q in x)}, "
                      f"A-only {b}, B-only {c}, exact McNemar p = {mcnemar(b, c):.4g}, {diff_text(b, c, len(both))}")


if __name__ == "__main__":
    main()
