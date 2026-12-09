"""D81 (Adi, Dec 8): pick 50 failed episodes per source for watched failure labels. Seeded, spread across tasks.

Sources (results already on Bouchet):
  robocasa_single: fsc_points_3d_dist_all18 150k, 18 tasks x 50 target, seeds 1000-1049 (results/*_policy_only_
                   fsc_points_3d_dist_all18_150000_<Task>.csv)
  robocasa_chain:  D37 tuck-low chains, 3D 240k, oracle2 base (results/parts/ladder_d34_tucklow_3d_240k/
                   {cab,fix,sink}_gated_home_base_oracle2_shard*.csv), valid scenes only
  libero_p:        arm P lift3 + demo carry rule, 13 x 50 = 386/650 (results/parts/libero_pilot_gate2_seam_lift3_<task>/
                   P_shard*.csv)
Selection: per group (task or chain), failures in a seeded random order; take one from each group in turn until 50.

  python -m policy.d81_select --out $SCR/d81/selection.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from policy import paths

N, SEED = 50, 81


def rows(pattern: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(pattern)):
        out += list(csv.DictReader(open(f)))
    return out


def round_robin(groups: dict, n: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    order = {g: list(rng.permutation(v)) for g, v in sorted(groups.items())}
    picked = []
    while len(picked) < n and any(order.values()):
        for g in sorted(order):
            if order[g] and len(picked) < n:
                picked.append(order[g].pop(0))
    return picked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = paths.REPO / "results"
    sel, counts = {}, {}

    g = defaultdict(list)
    seen = set()
    for r in rows(str(R / "*_policy_only_fsc_points_3d_dist_all18_150000_*.csv")):
        key = (r["task"], int(r["seed"]))
        if key in seen:
            continue
        seen.add(key)
        if int(r["success"]) == 0:
            g[r["task"]].append(f'{r["task"]}:{r["seed"]}')
    counts["robocasa_single"] = {"episodes": len(seen), "failed": sum(map(len, g.values()))}
    sel["robocasa_single"] = [dict(zip(("task", "seed"), (s.split(":")[0], int(s.split(":")[1]))))
                              for s in round_robin(g, N, SEED)]

    g, seen = defaultdict(list), set()
    for r in rows(str(R / "parts/ladder_d34_tucklow_3d_240k/*_gated_home_base_oracle2_shard*.csv")):
        ch = r["task"].replace("ladder_", "")
        key = (ch, int(r["seed"]))
        if key in seen or r.get("valid") != "1":
            continue
        seen.add(key)
        if int(r["success"]) == 0:
            g[ch].append(f'{ch}:{r["seed"]}:{r.get("step_success", "")}')
    counts["robocasa_chain"] = {"episodes": len(seen), "failed": sum(map(len, g.values()))}
    sel["robocasa_chain"] = [dict(chain=s.split(":")[0], seed=int(s.split(":")[1]), step_success=s.split(":")[2])
                             for s in round_robin(g, N, SEED)]

    g, seen = defaultdict(list), set()
    for r in rows(str(R / "parts/libero_pilot_gate2_seam_lift3_*/P_shard*.csv")):
        key = (r["task"], int(r["episode"]))
        if key in seen:         # requeue duplicates (24 in this row): first row kept
            continue
        seen.add(key)
        if int(r["success"]) == 0:
            g[r["task"]].append(f'{r["task"]}|{r["episode"]}|{r.get("failed_at", "")}')
    counts["libero_p"] = {"episodes": len(seen), "failed": sum(map(len, g.values()))}
    sel["libero_p"] = [dict(task=s.split("|")[0], init=int(s.split("|")[1]), failed_at=s.split("|")[2])
                       for s in round_robin(g, N, SEED)]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"counts": counts, "seed": SEED, **sel}, indent=1))
    print(json.dumps(counts))
    for k in ("robocasa_single", "robocasa_chain", "libero_p"):
        print(k, len(sel[k]))


if __name__ == "__main__":
    main()
