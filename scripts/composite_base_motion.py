"""How much base motion composite demos use, per subtask, and whether the mapped atomic task's statistics allow it.

For each composite task and subtask name (mapped to an atomic task by policy.composite.atomic_for):
  frac_frames_base   share of frames whose base command (LeRobot action dims 0-2) exceeds 0.05
  frac_segs_moved    share of segments whose base moves more than 5 cm (from observation.state base x, y)
  med_disp_m         median base displacement per segment
  base_dead          the atomic task's stage-1 quantiles are constant on dims 0-2, so at test time the policy's
                     base output unnormalizes to exactly 0 for this subtask (policy/data.py Quantile)
Also the subtask order of the first demos (the composite evaluation scenes), to see where navigation sits.

    python scripts/composite_base_motion.py --stats CKPT_DIR/norm_stats.json --tasks DeliverStraw ...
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
        tb = load_composite_table(task, skip_episodes=())
        by = collections.defaultdict(list)
        for k, at in enumerate(tb["seg_task"]):
            by[(tb["seg_name"][k], at)].append(k)
        rows = []
        for (name, at), ks in sorted(by.items()):
            _, qa = task_quantiles(stats, at)
            fb, disp = [], []
            for k in ks:
                s, n = int(tb["starts"][k]), int(tb["lens"][k])
                act, st = tb["actions"][s:s + n], tb["states"][s:s + n]
                fb.append(np.abs(act[:, 0:3]).max(1) > 0.05)
                disp.append(float(np.linalg.norm(st[-1, 0:2] - st[0, 0:2])))
            fb = np.concatenate(fb)
            disp = np.array(disp)
            rows.append({"name": name, "atomic": at, "segments": len(ks), "frac_frames_base": round(float(fb.mean()), 3),
                         "frac_segs_moved": round(float((disp > 0.05).mean()), 3),
                         "med_disp_m": round(float(np.median(disp)), 3),
                         "base_dead": bool((~qa.valid[0:3]).all())})
        order = collections.Counter()
        for ep in sorted(set(int(e) for e in tb["seg_episode"]))[:20]:
            seq = [tb["seg_name"][k] for k in range(len(tb["lens"])) if int(tb["seg_episode"][k]) == ep]
            order[" > ".join(seq)] += 1
        out[task] = {"by_subtask": rows, "orders_first20": order.most_common(3)}
        print(task, json.dumps(out[task]), flush=True)
    print("JSON", json.dumps(out))


if __name__ == "__main__":
    main()
