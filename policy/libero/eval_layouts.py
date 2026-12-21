"""Eval layouts for the R1 leakage guard (finish plan section 10, R1 pilot: "leakage guard built first").

Writes every evaluation start layout that generated training data must stay away from: the 50 benchmark init
states of each task in libero_spatial/object/goal and in their LIBERO-PRO swap suites. For each state the
script sets it in the task's env and records the world xy of every BDDL object (the same names the generator
uses, env.obj_body_id). A swap task is keyed to the original task of the same name, because the generator
generates for the original task. Output: {"layouts": [{"task": "libero_spatial/<name>", "source": suite,
"init": i, "objects": {name: [x, y]}}, ...], "tasks": {...}} for gen_demos.py --eval-layouts.

Runs in the LIBERO-PRO venv (it has both the original and the swap suites), no imports from this repo:
    source $PROJ/libero-pro/env.sh; $LIBERO_BENCH_PY -I policy/libero/eval_layouts.py --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SUITES = ["libero_spatial", "libero_object", "libero_goal",
          "libero_spatial_swap", "libero_object_swap", "libero_goal_swap"]


def base_suite(suite: str) -> str:
    return suite[:-len("_swap")] if suite.endswith("_swap") else suite


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--suites", nargs="+", default=SUITES)
    a = ap.parse_args()
    from liberopro.liberopro import benchmark, get_libero_path     # the LIBERO-PRO package (pro_simcheck.py)
    from liberopro.liberopro.envs import OffScreenRenderEnv
    layouts, tasks = [], {}
    bd = benchmark.get_benchmark_dict()
    for suite in a.suites:
        s = bd[suite]()
        for tid in range(s.n_tasks):
            task = s.get_task(tid)
            key = f"{base_suite(suite)}/{task.name}"
            states = np.asarray(s.get_task_init_states(tid))
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
            env.seed(0)
            env.reset()
            e = env.env
            names = sorted(e.obj_body_id)
            for i, st in enumerate(states):
                env.set_init_state(st)
                objs = {o: np.asarray(e.sim.data.body_xpos[e.obj_body_id[o]][:2]).round(4).tolist() for o in names}
                layouts.append({"task": key, "source": suite, "tid": tid, "init": i, "objects": objs})
            tasks.setdefault(key, []).append({"suite": suite, "tid": tid, "language": str(task.language),
                                              "n_init": int(len(states)), "objects": names})
            env.close()
            print(suite, tid, key, len(states), len(names), flush=True)
    json.dump({"layouts": layouts, "tasks": tasks}, open(a.out, "w"))
    print("EVAL_LAYOUTS_DONE", len(layouts), "layouts,", len(tasks), "task keys", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
