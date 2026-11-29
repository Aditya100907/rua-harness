"""Composite subtask segments: counts and how well the mapped atomic task's statistics cover them.

For each composite task: segments per subtask name and mapped atomic task (policy.composite.atomic_for), and,
under the atomic task's stage-1 quantiles (the checkpoint's norm_stats.json), the share of action and state
values outside [-1.5, 1.5] and the action dims that move in the segments but are constant in the atomic task
(those dims unnormalize to a constant at test time, so the policy cannot use them for that subtask).
Writes JSON to stdout.

--write OUT: also compute per-subtask-type statistics from the composite segments themselves (policy.data
subtask_stats_from_tables, the ones --composite-seg-stats training uses) and save {"segment_stats": ...} to OUT,
for eval-only use with an older checkpoint (policy.composite --seg-stats OUT, or RUA_SEG_STATS=OUT). The report
then also gives each subtask's dead dims under the new statistics (`dead_action_dims_seg`).

    python scripts/composite_seg_stats.py --stats CKPT_DIR/norm_stats.json --tasks KettleBoiling ... [--write OUT]
"""
import argparse
import collections
import json

import numpy as np

from policy.data import load_composite_table, load_norm_stats, subtask_quantiles, subtask_stats_from_tables, task_quantiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--write", default="")
    a = ap.parse_args()
    stats = load_norm_stats(a.stats)
    tables = [load_composite_table(t) for t in a.tasks]
    seg = None
    if a.write:
        seg = dict(subtask_stats_from_tables(tables), holdout=20, source="composite segments of " + " ".join(a.tasks))
        with open(a.write, "w") as f:
            json.dump({"segment_stats": seg}, f)
    out = {}
    for task, tb in zip(a.tasks, tables):
        by = collections.defaultdict(list)
        for k, at in enumerate(tb["seg_task"]):
            by[(tb["seg_name"][k], at)].append(k)
        rows = []
        for (name, at), ks in sorted(by.items()):
            fr = np.concatenate([np.arange(tb["starts"][k], tb["starts"][k] + tb["lens"][k]) for k in ks])
            qs, qa = task_quantiles(stats, at)
            na, ns = qa.normalize(tb["actions"][fr]), qs.normalize(tb["states"][fr])
            moving = np.ptp(tb["actions"][fr], 0) > 1e-6
            extra = {}
            if seg:
                _, qa2 = subtask_quantiles({"segment_stats": seg}, subtask=name)
                extra["dead_action_dims_seg"] = [int(d) for d in np.where(moving & ~qa2.valid)[0]]
                extra["act_max_abs_seg"] = round(float(np.abs(qa2.normalize(tb["actions"][fr])[:, qa2.valid]).max()), 2)
            rows.append({**extra, "name": name, "atomic": at, "segments": len(ks), "frames": int(len(fr)),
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
