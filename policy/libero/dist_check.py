"""Train/eval check for points_3d_dist on LIBERO: the distance images the dataset builds for demo ep, frame 0 vs
the images LiberoPolicyRunner.dist_images builds live after resetting the simulator to that demo state, with the
same command points (the labels' grasp/place, no noise). Also prints the live task_command points vs the labels'.

    python -m policy.libero.dist_check --prims-dir DIR --task libero_90/... --ep 0 --out x.png
"""
from __future__ import annotations

import argparse

import numpy as np

from policy.libero import prims as P
from policy.libero import sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prims-dir", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import os
    import h5py
    from libero.libero import get_libero_path
    from policy.libero.data import LiberoDataset, demo_path
    from policy.libero.eval import LiberoPolicyRunner
    ds = LiberoDataset([a.task], fmt="points_3d_dist", prims_dir=a.prims_dir, point_noise_cm=0.0)
    lab = ds.plabels[0]["episodes"][a.ep]
    train = ds._dist_images(0, a.ep, 0, lab["grasp"], lab["place"])
    suite, name = a.task.split("/")
    env = sim.make_env(os.path.join(get_libero_path("bddl_files"), suite, name + ".bddl"), size=sim.RAW_SIZE)
    with h5py.File(demo_path(a.task), "r") as h:
        d = h["data"][sim.demo_keys(h)[a.ep]]
        sim.reset_to_demo(env, d)
        env.env.sim.set_state_from_flattened(d["states"][0])
        env.env.sim.forward()
    r = LiberoPolicyRunner.__new__(LiberoPolicyRunner)
    r.env, r.cams, r.cmd = env, ds.cams, None
    live_cmd = r.task_command()
    r.cmd = {"kv_text": "", "grasp": lab["grasp"], "place": lab["place"]}
    live = r.dist_images(None)
    print("cams", ds.cams, "text train:", ds.plabels[0]["text"], "| live:", live_cmd["kv_text"])
    print("grasp labels", np.round(lab["grasp"], 3), "live", np.round(live_cmd["grasp"], 3))
    print("place labels", None if lab["place"] is None else np.round(lab["place"], 3),
          "live", None if live_cmd["place"] is None else np.round(live_cmd["place"], 3))
    for k, c in enumerate(ds.cams):
        diff = np.abs(train[k].astype(int) - live[k].astype(int))
        print(f"{c}: mean abs diff per channel {diff.reshape(-1, 3).mean(0).round(2)}, "
              f"vs row-flipped live {np.abs(train[k].astype(int) - live[k][::-1].astype(int)).reshape(-1, 3).mean(0).round(2)}")
    if a.out:
        import imageio
        imageio.imwrite(a.out, np.concatenate([np.concatenate(list(train), 1), np.concatenate(list(live), 1)], 0))
    env.close()


if __name__ == "__main__":
    main()
