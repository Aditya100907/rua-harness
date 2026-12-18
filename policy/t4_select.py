"""T4a (orders Dec 18): pick existing eval episodes to rerun with frames saved (done / stuck data).

Per source run: every failed episode plus the same number of successes (seeded, spread over tasks), from the
18 x 50 target rows (seeds 1000-1049; duplicate rows of a (task, seed) keep the first). Writes
{run: {task: [seeds]}} plus the old outcome per episode, so the rerun can check that outcomes match.

    python -m policy.t4_select --out $SCR/t4a/selection.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from policy import paths

RUNS = {  # run note -> checkpoint folder (step 150k)
    "fsc_points_3d_dist_all18_150000": "fsc_points_3d_dist_all18",
    "fsc_points_3d_dist_all18_seed1_150000": "fsc_points_3d_dist_all18_seed1",
    "fsc_points_3d_dist_all18_seed2_150000": "fsc_points_3d_dist_all18_seed2",
    "fs_mse_sentence_all18_150000": "fs_mse_sentence_all18",
}
SEED = 4


def load(note: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(paths.REPO / "results" / f"*_policy_only_{note}_*.csv"))):
        if not re.search(rf"_policy_only_{note}_[A-Za-z]+\.csv$", f):
            continue
        for r in csv.DictReader(open(f)):
            k = (r["task"], int(r["seed"]))
            if k not in out and r.get("success") in ("0", "1") and 1000 <= k[1] < 1050:
                out[k] = int(r["success"])
    return out


def pick(rows: dict, rng) -> list:
    fails = [k for k, v in rows.items() if v == 0]
    oks = sorted(k for k, v in rows.items() if v == 1)
    by = defaultdict(list)
    for k in rng.permutation(len(oks)):
        by[oks[k][0]].append(oks[k])
    succ = []
    while len(succ) < len(fails) and any(by.values()):     # round robin over tasks
        for t in sorted(by):
            if by[t] and len(succ) < len(fails):
                succ.append(by[t].pop(0))
    return sorted(fails) + sorted(succ)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    sel, counts = {}, {}
    for note, ck in RUNS.items():
        rows = load(note)
        chosen = pick(rows, rng)
        d = defaultdict(list)
        for t, s in chosen:
            d[t].append(s)
        sel[note] = {"ckpt": f"{ck}/ckpt_0150000.pt", "tasks": {t: sorted(v) for t, v in sorted(d.items())},
                     "old": {f"{t}:{s}": rows[(t, s)] for t, s in chosen}}
        counts[note] = {"rows": len(rows), "chosen": len(chosen), "fails": sum(1 for k in chosen if rows[k] == 0)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"counts": counts, "seed": SEED, "runs": sel}))
    print(json.dumps(counts, indent=1))
    print("total", sum(c["chosen"] for c in counts.values()))


if __name__ == "__main__":
    main()
