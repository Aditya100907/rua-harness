"""Table for the robust-agent ablation (policy/commander/robust_agent.py).

    python scripts/robust_agent_summary.py results/*_agent_plus_policy_robust_robust_*.csv

Per condition and task: success with 95% Wilson interval, mean stages done (of n), episodes with at least one stage,
LLM calls, input and output tokens, wall seconds per episode, statuses; plus the judge's agreement with grading
(atomic: "yes" vs success after that skill; composite: "yes" vs a new stage reached by that skill).
Episodes the endpoint cut short (agent_status invalid_llm, or the older llm_error) are not results: they are left
out and counted per condition. Repeated (condition, task, episode) rows keep the last valid one. Wall seconds
leave out llm_wait_seconds (slot waits and 429 backoff) when the column is there.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import sys

ORDER = ["base_nocanon", "base", "plan", "plan_verify", "plan_verify_retry", "full"]
COMPOSITE = ["StackBowlsCabinet", "KettleBoiling", "WashLettuce", "DeliverStraw", "PrepareCoffee"]
ATOMIC = ["PickPlaceCounterToCabinet", "OpenDrawer", "TurnOnMicrowave"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * max(0, c - h)), round(100 * min(1, c + h))


def stages(p: str) -> int:
    return sum(int(kv.split("=")[1]) for kv in (p or "").split() if "=" in kv and kv.split("=")[1].isdigit())


def judge(rows):
    """(yes&ok, yes&not, no&ok, no&not) for step judgments, ok = the skill just judged raised the stage count
    (composite) or reached success (atomic)."""
    out = [0, 0, 0, 0]
    for r in rows:
        chain = json.loads(r.get("chain") or "[]")
        prev = 0
        for l in chain:
            now = stages(l.get("progress", ""))
            d = l.get("judged_done")
            ok = now > prev
            prev = max(prev, now)
            if d is True:
                out[0 if ok else 1] += 1
            elif d is False:
                out[2 if ok else 3] += 1
    return out


def mean(rows, k):
    v = [float(r[k]) for r in rows if r.get(k) not in (None, "")]
    return sum(v) / len(v) if v else 0.0


def invalid(r) -> bool:
    return (r.get("agent_status") or "").startswith(("invalid_llm", "llm_error"))


def main(files):
    last = {}
    for f in files:
        for r in csv.DictReader(open(f)):
            k = (r["condition"], r["task"], int(r["episode"]))
            if not invalid(r) or k not in last:
                last[k] = r
    for r in last.values():
        if r.get("llm_wait_seconds") not in (None, ""):
            r["seconds"] = str(float(r["seconds"]) - float(r["llm_wait_seconds"]))
    dropped = collections.Counter(k[0] for k, r in last.items() if invalid(r))
    rows = [r for r in last.values() if not invalid(r)]
    print("Excluded (invalid_llm / llm_error): " + (", ".join(f"{c} {n}" for c, n in sorted(dropped.items())) or "none"))
    print()
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["condition"], r["task"])].append(r)
    conds = [c for c in ORDER if any(k[0] == c for k in by)] + sorted({k[0] for k in by} - set(ORDER))
    print("| condition | task | success [95% CI] | stages done (mean of n) | eps with a stage | LLM calls | in tok | "
          "out tok | s/episode | robot s | skills | statuses |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for group, tasks in (("composite", COMPOSITE), ("atomic", ATOMIC)):
        for c in conds:
            allr = []
            for t in tasks:
                rs = by.get((c, t), [])
                if not rs:
                    continue
                allr += rs
                k, n = sum(int(r["success"]) for r in rs), len(rs)
                lo, hi = wilson(k, n)
                st = collections.Counter(r["agent_status"].split(":")[0] for r in rs)
                print(f"| {c} | {t} | {k}/{n} [{lo}, {hi}] | {mean(rs, 'stages_done'):.2f} of {rs[0]['n_stages']} | "
                      f"{sum(int(r['stages_done']) > 0 for r in rs)} | {mean(rs, 'llm_calls'):.1f} | "
                      f"{mean(rs, 'input_tokens'):.0f} | {mean(rs, 'output_tokens'):.0f} | {mean(rs, 'seconds'):.0f} | "
                      f"{mean(rs, 'robot_seconds'):.0f} | {mean(rs, 'n_skill'):.1f} | "
                      f"{', '.join(f'{a} {b}' for a, b in st.most_common())} |")
            if allr:
                k, n = sum(int(r["success"]) for r in allr), len(allr)
                lo, hi = wilson(k, n)
                frac = sum(float(r["stages_done"]) / max(1, float(r["n_stages"] or 1)) for r in allr) / n
                print(f"| **{c}** | **all {group}** | **{k}/{n} [{lo}, {hi}]** | {100 * frac:.0f}% of stages | "
                      f"{sum(int(r['stages_done']) > 0 for r in allr)} | {mean(allr, 'llm_calls'):.1f} | "
                      f"{mean(allr, 'input_tokens'):.0f} | {mean(allr, 'output_tokens'):.0f} | "
                      f"{mean(allr, 'seconds'):.0f} | {mean(allr, 'robot_seconds'):.0f} | {mean(allr, 'n_skill'):.1f} | |")
    print()
    print("| condition | group | judged yes: stage gained / not | judged no: stage gained / not | retries | recoveries | final checks (no) |")
    print("|---|---|---|---|---|---|---|")
    for c in conds:
        for group, tasks in (("composite", COMPOSITE), ("atomic", ATOMIC)):
            rs = [r for t in tasks for r in by.get((c, t), [])]
            if not rs or not any(int(r.get("verify") or 0) for r in rs):
                continue
            j = judge(rs)
            print(f"| {c} | {group} | {j[0]} / {j[1]} | {j[2]} / {j[3]} | {sum(int(r['n_retry']) for r in rs)} | "
                  f"{sum(int(r['n_recover']) for r in rs)} | {sum(int(r['n_final']) for r in rs)} "
                  f"({sum(int(r['n_final_no']) for r in rs)}) |")


if __name__ == "__main__":
    main(sys.argv[1:])
