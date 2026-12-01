"""Checks of the test-time-matched labels (labels_center) against the hindsight labels and eval.

1. Frame-0 left-camera images with both label sets drawn as training draws them (no noise):
   hindsight grasp green / place red, labels_center grasp cyan / place magenta. Written to --img-dir.
2. Eval's perfect command on demo scenes (sim.reset_to_episode, as eval --demo-scenes does) against the
   labels_center points of the same demo: max abs difference per point, in cm.

    python -m policy.relabel_check --labels-old $SCR/labels --labels-new $SCR/labels_center \
        --img-dir docs/img/relabel_check --n-img 3 --n-sim 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ["PickPlaceCounterToCabinet", "OpenDrawer", "TurnOnMicrowave"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-old", required=True)
    ap.add_argument("--labels-new", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--n-img", type=int, default=3)
    ap.add_argument("--n-sim", type=int, default=5)
    a = ap.parse_args()
    import cv2
    from policy import paths, sim
    from policy.commands_gt import perfect_command
    from policy.data import RoboCasaDataset
    from policy.label_commands import load_labels
    from policy.variants import CAM_IN_BASE, base_to_pixel, draw_points, world_to_base
    img_dir = Path(a.img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        old = {lb["episode"]: lb for lb in load_labels(task, Path(a.labels_old))}
        new = {lb["episode"]: lb for lb in load_labels(task, Path(a.labels_new))}
        eps = sorted(new)[:max(a.n_img, a.n_sim)]
        ds = RoboCasaDataset([task], cams=("left", "wrist"), episodes={task: eps})
        tb = ds.tables[0]
        for ep in eps[:a.n_img]:
            j = int(np.flatnonzero((ds.index[:, 1] == ep) & (ds.index[:, 2] == 0))[0])
            st = tb["states"][int(ds.index[j, 3])]
            s = ds[j]
            img = s["images"][0]
            for lbs, cols in ((old, ((0, 255, 0), (255, 0, 0))), (new, ((0, 255, 255), (255, 0, 255)))):
                lb = lbs[ep]
                uv = [base_to_pixel(world_to_base(np.asarray(lb[k]), st), "left") if lb.get(k) is not None else None
                      for k in ("grasp_world", "place_world")]
                img = draw_points(img, uv, colors=cols, r=4)
            big = cv2.resize(img, (512, 512), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(img_dir / f"{task}_ep{ep:03d}.png"), big[:, :, ::-1])
        ds_dir = paths.task_dir(task)
        env = sim.make_env(ds_dir, cams=None)
        diffs = []
        for ep in eps[:a.n_sim]:
            sim.reset_to_episode(env, ds_dir, ep)
            cmd = perfect_command(env, task, rng=np.random.default_rng(ep + 7))
            row = {"task": task, "episode": ep}
            for k, h in zip(("grasp_world", "place_world"), cmd["has"]):
                lb = new[ep].get(k)
                if h and lb is not None:
                    row[k + "_diff_cm"] = round(100 * float(np.abs(np.asarray(cmd[k]) - np.asarray(lb)).max()), 4)
                elif h or lb is not None:
                    row[k + "_diff_cm"] = "presence mismatch"
            row["kv_text_same"] = cmd["kv_text"] == new[ep]["kv_text"]
            diffs.append(row)
            print("RELABEL_CHECK", json.dumps(row), flush=True)
        env.close()


if __name__ == "__main__":
    main()
