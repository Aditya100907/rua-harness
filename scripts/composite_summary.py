"""Summary table for composite-task runs (policy alone and agent plus policy), one row per CSV group.

    python scripts/composite_summary.py results/2026-11-29_policy_only_composite_pa_horizon_KettleBoiling_s*.csv ...
    python scripts/composite_summary.py --groups "label=glob" "label2=glob2" ...

Per group: success with a 95% Wilson interval, episodes reaching each progress stage (the final progress
string, grading only), mean stages done, LLM calls, input and output tokens, wall and robot seconds per episode,
and the agent's stop reasons.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(int(r["success"]) for r in rows)
    lo, hi = wilson(k, n)
    stages = collections.OrderedDict()
    for r in rows:
        for kv in (r.get("progress") or "").split():
            if "=" in kv:
                a, b = kv.split("=", 1)
                stages[a] = stages.get(a, 0) + (1 if b.strip() in ("1", "True") else 0)
    mean = lambda c: sum(float(r.get(c) or 0) for r in rows) / max(n, 1)
    return {"n": n, "success": k, "ci": (round(100 * lo), round(100 * hi)), "stages": dict(stages),
            "stages_done": round(mean("stages_done"), 2), "llm_calls": round(mean("llm_calls"), 1),
            "in_tok": round(mean("input_tokens")), "out_tok": round(mean("output_tokens")),
            "wall_s": round(mean("seconds")), "robot_s": round(mean("robot_seconds")),
            "status": dict(collections.Counter((r.get("agent_status") or "")[:20] for r in rows))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", help="label=glob")
    a = ap.parse_args()
    print("| group | success [95% CI] | stages reached (episodes) | mean stages | LLM calls | in tok | out tok | wall s | robot s | stop |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for g in a.groups:
        label, pat = g.split("=", 1)
        rows = [r for f in sorted(glob.glob(pat)) for r in csv.DictReader(open(f))]
        s = summarize(rows)
        st = ", ".join(f"{k} {v}" for k, v in s["stages"].items())
        print(f"| {label} | {s['success']}/{s['n']} [{s['ci'][0]}, {s['ci'][1]}] | {st} | {s['stages_done']} | "
              f"{s['llm_calls']} | {s['in_tok']} | {s['out_tok']} | {s['wall_s']} | {s['robot_s']} | {s['status']} |")


if __name__ == "__main__":
    main()
