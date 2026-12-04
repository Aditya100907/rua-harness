"""LIBERO-PRO sim check (Adi Dec 4, matched row for William's swap baseline; Table 3, no training).

Question: can our LIBERO (robosuite 1.4.1) start a LIBERO-PRO swap episode in exactly the scene HexaShell's
bench (liberopro on robosuite 1.5.2) starts it in, for the same task and seed? Both sides follow HexaShell's
protocol (hexashell/benches/libero/sim.py LiberoSim.reset): np.random.seed(s), env.seed(s), reset,
set_init_state(states[s % 50]), 10 settle steps (still arm, gripper opening). Then each side dumps every
body's world position and quaternion, the qpos, and the agentview + wrist images.

    # 1. in the bench-libero venv (liberopro): writes the scene dumps and the init arrays as .npy
    python -I policy/libero/pro_simcheck.py pro --out DIR
    # 2. in our libero env: same scenes from the same BDDL files and init arrays
    python -m policy.libero.pro_simcheck ours --out DIR
    # 3. compare
    python -m policy.libero.pro_simcheck compare --out DIR

No imports from this repo, so step 1 runs in the bench venv as a plain script.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

TASKS = [("libero_spatial_swap", 0), ("libero_object_swap", 0), ("libero_goal_swap", 0)]
SEEDS = range(10)
SETTLE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
MOVES = np.array([[0.5, 0, 0, 0, 0, 0, -1], [0, 0.5, 0, 0, 0, 0, -1], [0, 0, 0.5, 0, 0, 0.3, 1],
                  [-0.5, -0.5, -0.5, 0.2, 0, 0, 1]])
CAMS = ["agentview", "robot0_eye_in_hand"]
SIZE = 256


def dump(env, rs, path: str) -> None:
    m, d = rs.sim.model, rs.sim.data
    names = [m.body_id2name(i) for i in range(m.nbody)]
    imgs = {}
    for c in CAMS:
        imgs[c] = np.asarray(rs.sim.render(camera_name=c, width=SIZE, height=SIZE)[::-1])
    np.savez_compressed(path, names=np.array(names), xpos=np.asarray(d.body_xpos).copy(),
                        xquat=np.asarray(d.body_xquat).copy(), qpos=np.asarray(d.qpos).copy(),
                        success=int(bool(rs._check_success())), **imgs)


def run_side(side: str, out: str) -> None:
    if side == "pro":
        from liberopro.liberopro import benchmark, get_libero_path
        from liberopro.liberopro.envs import OffScreenRenderEnv
    else:
        from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.errors import RandomizationError
    import robosuite
    os.makedirs(out, exist_ok=True)
    meta = {"side": side, "robosuite": robosuite.__version__}
    for suite, idx in TASKS:
        tag = f"{suite}_t{idx}"
        if side == "pro":
            s = benchmark.get_benchmark_dict()[suite]()
            task = s.get_task(idx)
            states = np.asarray(s.get_task_init_states(idx))
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            shutil.copy(bddl, os.path.join(out, tag + ".bddl"))
            np.save(os.path.join(out, tag + "_init.npy"), states)
            meta[tag] = {"bddl": bddl, "language": str(task.language), "n_init": int(len(states))}
        else:
            bddl = os.path.join(out, tag + ".bddl")
            states = np.load(os.path.join(out, tag + "_init.npy"))
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_names=CAMS, camera_heights=SIZE, camera_widths=SIZE,
                                 camera_depths=False, use_camera_obs=False, hard_reset=False)
        rs = env.env
        for seed in SEEDS:
            np.random.seed(seed)
            env.seed(seed)
            for _ in range(20):
                try:
                    rs.reset()
                    break
                except RandomizationError:
                    continue
            env.set_init_state(states[seed % len(states)])
            for _ in range(10):
                env.step(SETTLE.copy())
            dump(env, rs, os.path.join(out, f"{side}_{tag}_s{seed}.npz"))
            if seed < 3:   # controller check: the same fixed actions on both sides, hand path in world frame
                path = []
                for k in range(40):
                    obs, *_ = env.step(MOVES[k // 10].copy())
                    path.append(np.asarray(obs["robot0_eef_pos"]).copy())
                np.save(os.path.join(out, f"{side}_{tag}_s{seed}_eef.npy"), np.stack(path))
            print(side, tag, seed, flush=True)
        env.close()
    json.dump(meta, open(os.path.join(out, f"{side}_meta.json"), "w"), indent=1)


def compare(out: str) -> None:
    rows = []
    for suite, idx in TASKS:
        tag = f"{suite}_t{idx}"
        for seed in SEEDS:
            a = np.load(os.path.join(out, f"pro_{tag}_s{seed}.npz"))
            b = np.load(os.path.join(out, f"ours_{tag}_s{seed}.npz"))
            pa = dict(zip(a["names"], a["xpos"]))
            pb = dict(zip(b["names"], b["xpos"]))
            common = sorted(set(pa) & set(pb))
            err = {n: float(np.linalg.norm(pa[n] - pb[n]) * 100) for n in common}
            worst = sorted(err.items(), key=lambda kv: -kv[1])[:3]
            img = float(np.abs(a["agentview"].astype(float) - b["agentview"].astype(float)).mean())
            rows.append(dict(task=tag, seed=seed, n_bodies=(len(pa), len(pb), len(common)),
                             max_cm=round(max(err.values()), 2), worst=[(n, round(e, 2)) for n, e in worst],
                             qpos_len=(len(a["qpos"]), len(b["qpos"])), img_absdiff=round(img, 2),
                             success=(int(a["success"]), int(b["success"]))))
        for seed in range(3):
            pa, pb = (np.load(os.path.join(out, f"{x}_{tag}_s{seed}_eef.npy")) for x in ("pro", "ours"))
            rows.append(dict(task=tag, seed=seed, eef_path_max_cm=round(float(np.linalg.norm(pa - pb, axis=1).max() * 100), 2),
                             eef_travel_cm=(round(float(np.linalg.norm(pa[-1] - pa[0]) * 100), 1),
                                            round(float(np.linalg.norm(pb[-1] - pb[0]) * 100), 1))))
    for r in rows:
        print(json.dumps(r))
    json.dump(rows, open(os.path.join(out, "compare.json"), "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=["pro", "ours", "compare"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.side == "compare":
        compare(a.out)
    else:
        run_side(a.side, a.out)


if __name__ == "__main__":
    sys.exit(main())
