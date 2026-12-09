"""Step-280 check (4a, Dec 8): which fixture joint makes collateral_fixture fire, and does it move on its own?

  zero-action rollout of a scene (same seed as eval):  python -m policy.d85_fixjoint --task CoffeeSetupMug --seed 1020
  read a state npz logged with RUA_CFIX_JOINTS=1:      python -m policy.d85_fixjoint --npz X_state.npz [--prefix s2_]
Prints per joint: max change, first step over 0.02, and the grip site's distance to the joint's body at that step.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

COLL_FIX = 0.02


def report(a: dict, tag: str) -> None:
    names, d = a["cfix_names"], np.abs(a["cfix_j"])
    gd = a.get("cfix_gd")
    grip = a.get("grip")
    print(f"== {tag}: {len(d)} steps, {len(names)} fixture joints")
    if "jmove" in a:
        jm = np.asarray(a["jmove"])
        cross = np.flatnonzero(jm >= COLL_FIX)
        print(f"  TARGET joint(s): max move {np.nanmax(jm):.3f}, first >=0.02 at step {int(cross[0]) if len(cross) else -1}")
    for j in np.argsort(-d.max(0))[:5]:
        cross = np.flatnonzero(d[:, j] >= COLL_FIX)
        k = int(cross[0]) if len(cross) else -1
        extra = ""
        if k >= 0 and gd is not None:
            extra = (f" | grip-to-body {100 * gd[k, j]:.0f} cm at crossing (min {100 * gd[:, j].min():.0f} cm)"
                     f" | grip cmd {grip[k]:+.0f}" if grip is not None else "")
        print(f"  {names[j]:45s} max {d[:, j].max():.3f}  first >=0.02 at step {k}{extra}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--steps", type=int, default=0, help="0 = the task's horizon")
    ap.add_argument("--npz")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    if a.npz:
        z = np.load(a.npz)
        report({k[len(a.prefix):]: z[k] for k in z.files if k.startswith(a.prefix)}, f"{a.npz} {a.prefix}")
        return
    os.environ["RUA_CFIX_JOINTS"] = "1"
    from policy import paths, sim
    from policy.state_log import RoboCasaStateLog
    env = sim.make_env(paths.task_dir(a.task), cams=None)
    env.rng = np.random.default_rng(a.seed)
    env.reset()
    slog = RoboCasaStateLog(env, a.task)
    act = np.zeros(env.action_dim)
    print("target joint qpos addresses:", slog.joints)
    for _ in range(a.steps or paths.horizon(a.task)):
        env.step(act)
        slog.step(0.0)
    report(slog.arrays(), f"zero action {a.task} seed {a.seed}")


if __name__ == "__main__":
    main()
