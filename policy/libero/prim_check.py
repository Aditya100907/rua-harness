"""Check images for LIBERO primitive cuts (look at them by eye before training).

Per task one PNG: one row per demo (first --demos segmented demos); columns = the agentview frame at each segment
start, labelled with the primitive name, plus the whole-task distance map of frame 0 (grasp, place, height
channels as RGB) built from the re-rendered point map. No simulator needed.

    python -m policy.libero.prim_check --prims-dir DIR --tasks libero_90/... --out DIR/check
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from policy.libero import prims as P
from policy.libero import sim


def task_image(prims_dir: str, task: str, demos: int = 5, size: int = 128) -> np.ndarray:
    import cv2
    import h5py
    from policy.libero.data import demo_path
    from policy.variants import distmap_to_image
    lab = P.load_labels(prims_dir, task)
    eps = sorted(lab["episodes"])[:demos]
    rows = []
    with h5py.File(demo_path(task), "r") as f:
        keys = sim.demo_keys(f)
        for ep in eps:
            v = lab["episodes"][ep]
            rgb = f["data"][keys[ep]]["obs"]["agentview_rgb"]
            tiles = []
            for sg in v["segments"]:
                im = sim.upright(rgb[sg["start"]], size).copy()
                cv2.putText(im, f"{sg['name']} {sg['start']}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
                tiles.append(im)
            pm = np.load(P.pm_file(prims_dir, task, ep), mmap_mode="r")[0, 0].astype(np.float32)
            dm = distmap_to_image(pm, v["grasp"], v["place"])
            tiles.append(cv2.resize(dm, (size, size), interpolation=cv2.INTER_NEAREST))
            rows.append(np.concatenate(tiles, 1))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    return np.concatenate(rows, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prims-dir", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--demos", type=int, default=5)
    a = ap.parse_args()
    import imageio
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for t in a.tasks:
        img = task_image(a.prims_dir, t, a.demos)
        p = Path(a.out) / f"{t.replace('/', '__')}.png"
        imageio.imwrite(p, img)
        print("wrote", p, img.shape)


if __name__ == "__main__":
    main()
