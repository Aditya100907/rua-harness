"""Final frames of the gate-4 LIBERO episodes (LIBERO-10 tasks 0, 2, 3; oracle-target row), for William's
done-check work. Restores each episode's saved final simulator state (full_system --final-size) and renders the
front (agentview) and wrist cameras: color PNG and metric depth as uint16 millimetres (0 = no depth, beyond 5 m).
Also writes steps.csv: per episode and per expected step, the simulator's answer (steps_true), plus the episode's
success and whether the agent said "done".

    python -m policy.libero.export_final_frames --epdir-root $SCR/full_system_v2 --note dcfull_oracle_home \
        --csv-root results/parts --out william/gate4_libero --size 256
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from policy.libero import full_system as FS
from policy.libero import prims as P
from policy.libero import sim

QUESTIONS = {0: ["alphabet soup is in the basket", "tomato sauce is in the basket"],
             2: ["stove is turned on", "moka pot is on the stove"],
             3: ["black bowl is in the bottom drawer of the cabinet", "bottom drawer of the cabinet is closed"]}


def render(env, cam: str, size: int):
    e = env.env
    rgb, d = e.sim.render(camera_name=cam, width=size, height=size, depth=True)
    z = P.depth_real(e, np.asarray(d, np.float64))[::-1]
    mm = np.where(z > 5.0, 0, np.round(z * 1000)).astype(np.uint16)
    return np.asarray(rgb)[::-1].copy(), mm


def main() -> None:
    import imageio
    ap = argparse.ArgumentParser()
    ap.add_argument("--epdir-root", required=True)
    ap.add_argument("--note", default="dcfull_oracle_home")
    ap.add_argument("--csv-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows = []
    for task, name in FS.L10.items():
        env = FS.sim.make_env(FS.bddl_path("libero_10", name), size=sim.RAW_SIZE)
        env.env.sim.model.site_rgba[:, 3] = 0.0     # hide debug sites (grip-site ray), as in the camera observations
        for r in csv.DictReader(open(Path(a.csv_root) / f"fsv2_{a.note}_t{task}.csv")):
            scene = int(r["scene"])
            ed = Path(a.epdir_root) / f"{a.note}_t{task}" / f"ep_t{task}_s{scene}"
            st = np.load(ed / "final_state.npy")
            env.env.sim.set_state_from_flattened(st)
            env.env.sim.forward()
            for cam, tag in (("agentview", "front"), ("robot0_eye_in_hand", "wrist")):
                rgb, mm = render(env, cam, a.size)
                imageio.imwrite(out / "frames" / f"t{task}_s{scene:02d}_{tag}_color.png", rgb)
                imageio.imwrite(out / "frames" / f"t{task}_s{scene:02d}_{tag}_depth_mm.png", mm)
            truth = json.loads(r["steps_true"])
            for k, q in enumerate(QUESTIONS[task]):
                rows.append(dict(task=task, task_name=name, scene=scene, step=k, statement=q,
                                 sim_answer=int(bool(truth[k])), episode_success=int(r["success"]),
                                 agent_said_done=int(r["agent_claimed_success"]),
                                 frame_prefix=f"frames/t{task}_s{scene:02d}"))
        env.close()
    with open(out / "steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", len(rows), "rows and", 4 * len(rows) // 2, "frames to", out)


if __name__ == "__main__":
    main()
