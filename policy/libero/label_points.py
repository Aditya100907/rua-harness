"""Label every LIBERO demo with its points_2d command (policy/libero/points.py). Runs in envs/libero, CPU.

For each demo: load its scene XML and first state, read the grasp object and place target positions,
project them into the agentview camera at 256 px. Writes one JSON per suite,
{'<suite>/<task>': {episode: command}}, and a check image per task: the demo's own recorded agentview
frame 0 (the pixels training sees) with the marks drawn, so a wrong projection is visible.

    python -m policy.libero.label_points --suites libero_spatial libero_object --out $SCR/labels_libero
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy.libero import points, sim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object"])
    ap.add_argument("--out", default=None, help="labels folder (default $LIBERO_LABELS or scratch/labels_libero)")
    ap.add_argument("--n", type=int, default=0, help="demos per task (0 = all)")
    args = ap.parse_args()
    import h5py
    import imageio
    out = Path(args.out) if args.out else points.labels_path("x").parent
    out.mkdir(parents=True, exist_ok=True)
    for suite in args.suites:
        labels = {}
        for tid in range(sim.n_tasks(suite)):
            info = sim.task_info(suite, tid)
            key = f"{suite}/{info['name']}"
            env = sim.make_env(info["bddl"], render=False)
            labels[key] = {}
            with h5py.File(info["demo"], "r") as h:
                keys = sim.demo_keys(h)
                for ep, k in enumerate(keys[:args.n or None]):
                    d = h["data"][k]
                    sim.reset_to_demo(env, d)
                    cmd = points.command(env, size=256)
                    labels[key][ep] = cmd
                    if ep == 0:
                        img = sim.upright(d["obs"][sim.CAMERAS[points.CAM][1]][0], 256)
                        imageio.imwrite(out / f"check_{suite}_task{tid:02d}.png", points.mark(img, cmd))
            env.close()
            uv = np.array([c["uv"][0][:2] for c in labels[key].values()])
            print(f"{key}: {len(labels[key])} demos, grasp '{cmd['grasp']}' place '{cmd['place']}', "
                  f"text '{cmd['kv_text']}', grasp px mean {uv.mean(0).round(1)} sd {uv.std(0).round(1)}", flush=True)
        (out / f"{suite}.json").write_text(json.dumps(labels))
        print("wrote", out / f"{suite}.json", flush=True)


if __name__ == "__main__":
    main()
