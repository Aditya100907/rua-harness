"""Primitives (b): reach from random starts, as a distance curve, plus where the demos' own reaches end.

  python scripts/prim_reach_summary.py curve results/*_prim_*rand*.csv
      per CSV: share of episodes whose closest eef-target distance is within 2/4/6/8/10/15 cm, and the median
      closest distance. 6 cm is the pre-registered success line; the rest is context.
  python scripts/prim_reach_summary.py demo --tasks OpenDrawer ...
      for every segmented training demo: distance (cm) from the eef to the reach target at the last reach frame,
      i.e. where the demonstrator stopped reaching and the grasp (or move) began. Needs the datasets.

Start distance d0 (cm) is column d0_cm (CSVs written before Dec 1 20:00 kept it in demo_len).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
TH = (2, 4, 6, 8, 10, 15)


def curve(files: list[str]) -> None:
    print(f"{'file':70s} {'n':>4s} " + " ".join(f"<={t:>2d}cm" for t in TH) + "  median_cm  median_d0")
    for f in files:
        rows = list(csv.DictReader(open(f)))
        d = np.array([float(r["min_dist_cm"]) for r in rows if r["min_dist_cm"] != ""])
        d0 = np.array([float(r.get("d0_cm") or r["demo_len"]) for r in rows if (r.get("d0_cm") or r["demo_len"]) != ""])
        if not len(d):
            continue
        share = " ".join(f"{(d <= t).sum():3d}/{len(d):<3d}" for t in TH)
        print(f"{Path(f).name[:70]:70s} {len(d):4d} {share}  {np.median(d):9.1f}  {np.median(d0) if len(d0) else float('nan'):9.1f}")


def demo(tasks: list[str], holdout: int) -> None:
    from policy import paths
    from policy.label_commands import eef_world
    from policy.prim_eval import _demo_states
    from policy.primitives import train_episodes, load_segments
    eps = train_episodes(tasks, None, holdout)
    for task in tasks:
        ds, labels, out = paths.task_dir(task), load_segments(task, None), []
        for ep in eps[task]:
            st = _demo_states(ds, ep)
            for sg in labels[ep]:
                if sg["name"] == "reach" and sg.get("target_world") is not None:
                    out.append(np.linalg.norm(eef_world(st[sg["end"] - 1]) - np.asarray(sg["target_world"])) * 100)
        d = np.array(out)
        print(f"{task:28s} n={len(d):4d}  reach-end distance cm: p10 {np.percentile(d, 10):.1f}  median "
              f"{np.median(d):.1f}  p90 {np.percentile(d, 90):.1f}  " +
              " ".join(f"<={t}:{(d <= t).mean():.0%}" for t in TH))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["curve", "demo"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--tasks", nargs="+", default=["PickPlaceCounterToCabinet", "OpenDrawer", "TurnOnMicrowave"])
    ap.add_argument("--prim-holdout", type=int, default=50)
    a = ap.parse_args()
    curve(a.files) if a.cmd == "curve" else demo(a.tasks, a.prim_holdout)
