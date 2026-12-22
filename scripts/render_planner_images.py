"""Render the planner's first images (front=left, wrist) for chain scenes, for a renderer comparison (research 438 A3).
Same env construction as full_system_robocasa episode (cams left/right/wrist, depth). No policy, no LLM.
    python scripts/render_planner_images.py --chain cab --seeds 7000,7001 --out x.npz
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from policy import ladder, sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default="cab")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base, _ = ladder.CHAINS[a.chain]
    env = ladder.make_env(base, ["left", "right", "wrist"], depth=True)
    seeds, front, wrist = [], [], []
    for seed in (int(x) for x in a.seeds.split(",")):
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        steps, why = ladder.build_chain(env, a.chain, obs)
        if steps is None:
            print(f"seed {seed} invalid: {why}", flush=True)
            continue
        f, w = sim.images(ladder.refresh(env), ["left", "wrist"])
        seeds.append(seed); front.append(np.asarray(f, np.uint8)); wrist.append(np.asarray(w, np.uint8))
    np.savez_compressed(a.out, seeds=np.array(seeds), front=np.stack(front), wrist=np.stack(wrist),
                        renderer=os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "default"))
    print("RENDER_DONE", len(seeds), a.out, flush=True)


if __name__ == "__main__":
    main()
