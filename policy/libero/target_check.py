"""Quality check 7 (orders Dec 18): moving the 3D target changes the policy's action.

For each task: benchmark init state 0, settle, query the policy with the oracle target, then with the target moved
10 cm along base x and along base y. Reports the mean |delta| of the first 8 actions' translation (dims 0-2) and the
direction agreement (cosine between the summed translation change and the target shift). A policy that ignores the
target gives ~0 change.

    python -m policy.libero.target_check --ckpt CK --prims-dir DIR --name pick [--tasks ...] --out OUT.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from policy.libero import prims as P
from policy.libero import sim
from policy.libero.eval import LiberoPolicyRunner
from policy.libero.prim_eval import Grader, oracle_cmd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prims-dir", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--name", default="pick", help="primitive text; 'whole' = the whole-task command (arm A)")
    ap.add_argument("--shift-cm", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from libero.libero import benchmark, get_libero_path
    runner = LiberoPolicyRunner(a.ckpt, device="cpu")
    res = {}
    for key in a.tasks:
        suite, name = key.split("/")
        bm = benchmark.get_benchmark_dict()[suite]()
        tid = [bm.get_task(i).name for i in range(bm.n_tasks)].index(name)
        env = sim.make_env(f'{get_libero_path("bddl_files")}/{suite}/{name}.bddl', size=sim.RAW_SIZE)
        obs = sim.reset_to_state(env, sim.init_states(bm.get_task(tid))[0])
        for _ in range(sim.WAIT_STEPS):
            obs, _, _, _ = env.step(sim.NOOP)
        g = Grader(env)
        labels = P.load_labels(a.prims_dir, key)
        runner.set_task(key, labels["text"])
        runner.env = env
        if a.name == "whole":
            c = runner.task_command()
            text, tgt, goal = c["kv_text"], c["grasp"], c.get("place")
        else:
            c = oracle_cmd(a.name, g, {})
            text, tgt, goal = P.prim_text(a.name), c["target"], c["goal"]
        out = {}
        for tag, d in (("base", np.zeros(3)), ("x", np.array([1, 0, 0])), ("y", np.array([0, 1, 0]))):
            torch.manual_seed(0)
            runner.set_points(text, (np.asarray(tgt) + a.shift_cm / 100 * d).tolist(), goal)
            out[tag] = np.asarray(runner.act(obs))[:8, :3]
        r = {}
        for ax, d in (("x", np.array([1.0, 0, 0])), ("y", np.array([0, 1.0, 0]))):
            dl = out[ax] - out["base"]
            s = dl.sum(0)
            r[ax] = {"mean_abs_delta": round(float(np.abs(dl).mean()), 4),
                     "cos_to_shift": round(float(s @ d / (np.linalg.norm(s) + 1e-9)), 3)}
        r["base_mean_abs"] = round(float(np.abs(out["base"]).mean()), 4)
        res[key] = r
        print(key, json.dumps(r), flush=True)
        env.close()
    json.dump({"ckpt": a.ckpt, "name": a.name, "shift_cm": a.shift_cm, "tasks": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
