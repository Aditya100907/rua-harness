"""Composite subtask segments: counts and how well the mapped atomic task's statistics cover them.

For each composite task: segments per subtask name and mapped atomic task (policy.composite.atomic_for), and,
under the atomic task's stage-1 quantiles (the checkpoint's norm_stats.json), the share of action and state
values outside [-1.5, 1.5] and the action dims that move in the segments but are constant in the atomic task
(those dims unnormalize to a constant at test time, so the policy cannot use them for that subtask).
Writes JSON to stdout.

    python scripts/composite_seg_stats.py --stats CKPT_DIR/norm_stats.json --tasks KettleBoiling ...
"""
import argparse
import collections
import json

import numpy as np

from policy.data import load_composite_table, load_norm_stats, task_quantiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    a = ap.parse_args()
    stats = load_norm_stats(a.stats)
    out = {}
    for task in a.tasks:
        tb = load_composite_table(task)
        by = collections.defaultdict(list)
        for k, at in enumerate(tb["seg_task"]):
            by[(tb["seg_name"][k], at)].append(k)
        rows = []
        for (name, at), ks in sorted(by.items()):
            fr = np.concatenate([np.arange(tb["starts"][k], tb["starts"][k] + tb["lens"][k]) for k in ks])
            qs, qa = task_quantiles(stats, at)
            na, ns = qa.normalize(tb["actions"][fr]), qs.normalize(tb["states"][fr])
            moving = np.ptp(tb["actions"][fr], 0) > 1e-6
            rows.append({"name": name, "atomic": at, "segments": len(ks), "frames": int(len(fr)),
                         "example": tb["instr"][ks[0]],
                         "act_out_1p5": round(float((np.abs(na[:, qa.valid]) > 1.5).mean()), 4),
                         "state_out_1p5": round(float((np.abs(ns[:, qs.valid]) > 1.5).mean()), 4),
                         "dead_action_dims": [int(d) for d in np.where(moving & ~qa.valid)[0]]})
        out[task] = {"segments": int(len(tb["lens"])), "frames": int(tb["lens"].sum()),
                     "demo_frames": int(len(tb["states"])), "by_subtask": rows}
        print(task, out[task]["segments"], out[task]["frames"], flush=True)
    print("JSON", json.dumps(out))


if __name__ == "__main__":
    main()
