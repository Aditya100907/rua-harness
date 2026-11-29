"""Agent-strength table: our commander driven by open models of different strength (docs/vlm_commander.md).

    python scripts/vlm_strength_summary.py --agents qwen3vl8b qwen3vl32b flashycrc --episodes 20

Reads results/*_agent_plus_policy_vlm_<agent>_<run>_<step>[_snap]_<task>.csv (scripts/vlm_strength_client.sh) and,
as the reference, perfect-command rows of the same checkpoint and seeds (results/*_policy_only_<run>_<step>_<task>.csv).
Prints Markdown: success per task with a 95% Wilson interval, median first grasp error (grading only), mean LLM
calls, input and output tokens, and wall seconds per episode.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import re
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
TASKS = ["PickPlaceCounterToCabinet", "OpenDrawer", "TurnOnMicrowave"]
SHORT = {"PickPlaceCounterToCabinet": "PickPlace", "OpenDrawer": "Drawer", "TurnOnMicrowave": "Microwave"}
CONFIGS = ["fs_mse_sentence_20000", "fsc_points_2d_p2_20000", "fsc_points_2d_p2_20000_snap", "tw_points_2d_20000",
           "tw_points_2d_20000_snap"]
# full-system rows (docs/vlm_commander.md, "Full system"): canon = --canonicalize, ptr = --pointer pointer_v1
FULL = ["fs_mse_sentence_20000", "fs_mse_sentence_20000_canon",
        "fs_mse_points_2d_20000", "fs_mse_points_2d_20000_snap", "fs_mse_points_2d_20000_canon",
        "fs_mse_points_2d_20000_canon_ptr",
        "fsc_points_2d_p2_20000", "fsc_points_2d_p2_20000_snap", "fsc_points_2d_p2_20000_canon",
        "fsc_points_2d_p2_20000_canon_ptr",
        "tw_points_2d_20000", "tw_points_2d_20000_snap", "tw_points_2d_20000_canon", "tw_points_2d_20000_canon_ptr"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rows(pattern: str) -> list:
    out = {}
    for f in sorted(glob.glob(str(R / pattern))):
        for r in csv.DictReader(open(f)):
            out[(r["task"], r["seed"], r.get("command_mode", ""))] = r
    return list(out.values())


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", default=["qwen3vl8b", "qwen3vl32b", "flashycrc"])
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--full", action="store_true", help="the full-system configs (FULL)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=1000)
    a = ap.parse_args()
    seeds = {str(a.seed0 + i) for i in range(a.episodes)}
    if a.full:
        a.configs = FULL
    print("| agent | checkpoint | " + " | ".join(SHORT[t] for t in TASKS) + " | total [95% CI] | perfect cmds "
          "| grasp err cm (median) | LLM calls | in tok | out tok | s/episode | statuses |")
    print("|---|---|" + "---|" * len(TASKS) + "---|---|---|---|---|---|---|---|")
    for cfg in a.configs:
        base = re.sub(r"(_(snap|canon|ptr))+$", "", cfg)
        ref = [r for t in TASKS for r in rows(f"*_policy_only_{base}_{t}.csv")
               if r["seed"] in seeds and r.get("command_mode", "perfect") in ("", "perfect", "sentence", "kv_text")]
        refk, refn = sum(int(r["success"]) for r in ref), len(ref)
        for ag in a.agents:
            per, allr = [], []
            for t in TASKS:
                rs = [r for r in rows(f"*_agent_plus_policy_vlm_{ag}_{cfg}_{t}.csv") if r["seed"] in seeds]
                allr += rs
                per.append(f"{sum(int(r['success']) for r in rs)}/{len(rs)}" if rs else "-")
            if not allr:
                continue
            k, n = sum(int(r["success"]) for r in allr), len(allr)
            lo, hi = wilson(k, n)
            g = [fnum(r["grasp_err_cm"]) for r in allr if fnum(r["grasp_err_cm"]) is not None]
            m = lambda key: st.mean(fnum(r[key]) or 0 for r in allr)
            stat = {}
            for r in allr:
                s = r["agent_status"].split(":")[0]
                stat[s] = stat.get(s, 0) + 1
            gs = f"{st.median(g):.1f} (n={len(g)})" if g else "-"
            ref_s = f"{refk}/{refn}" if refn else "-"
            if cfg.endswith("_ptr"):        # reference: perfect words with the pointing model's points
                pr = [r for t in TASKS for r in rows(f"*_policy_only_{base}_pointer_pointer_v1_{t}.csv")
                      if r["seed"] in seeds]
                if pr:
                    ref_s += f" (perfect words + pointer {sum(int(r['success']) for r in pr)}/{len(pr)})"
            print(f"| {ag} | {cfg} | " + " | ".join(per) + f" | {k}/{n} ({100*k/n:.0f}%) [{100*lo:.0f}, {100*hi:.0f}] "
                  f"| {ref_s} | {gs} | ", end="")
            print(f"{m('llm_calls'):.1f} | {m('input_tokens'):.0f} | {m('output_tokens'):.0f} | {m('seconds'):.0f} | "
                  + ", ".join(f"{s} {c}" for s, c in sorted(stat.items())) + " |")


if __name__ == "__main__":
    main()
