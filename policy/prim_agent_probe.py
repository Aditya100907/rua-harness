"""Offline check of the primitive agent (research D60 pre-test): plan and point calls on saved chain step-start
states, no policy and no execution.

For each saved state (ladder.save_step_state files <chain>_<seed>_<k>.npz) the scene is rebuilt (env.reset(seed),
build_chain), set to the saved state, and the agent (policy/prim_agent.Agent, LLM order + pointer targets) plans step
k once. Logged per state: the plan, whether it equals the scripted order, whether each move's direction word
matches the simulator's move direction (nearest of the 6 words to the oracle goal - target in the robot frame;
grading only), and the pointing errors (cm) against simulator truth.

    python -m policy.prim_agent_probe --states $SCR/d52_states/v2_s0 --pointer $PROJ/checkpoints/pointer_v1/pointer.pt \
        --per-chain 40 --out results/prim_agent_probe.jsonl
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np


def nearest_word(v_base) -> str:
    basis = {"away_from_robot": [1, 0, 0], "toward_robot": [-1, 0, 0], "left": [0, 1, 0], "right": [0, -1, 0],
             "up": [0, 0, 1], "down": [0, 0, -1]}
    return max(basis, key=lambda w: float(np.dot(v_base, basis[w])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--pointer", required=True)
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--per-chain", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from scipy.spatial.transform import Rotation as R
    from policy import ladder
    from policy.prim_agent import Agent
    from policy.prim_chain import plan
    from policy.prim_eval import Grader, oracle_points
    files = sorted(Path(a.states).glob("*.npz"))
    by_chain: dict = {}
    for f in files:
        chain, seed, k = f.stem.rsplit("_", 2)
        by_chain.setdefault(chain, []).append((int(seed), int(k), f))
    agent = Agent("llm", "pointer", a.pointer, a.url, a.model, a.out.replace(".jsonl", "_agent.jsonl"))
    out = open(a.out, "a")
    for chain, items in sorted(by_chain.items()):
        random.Random(0).shuffle(items)
        items = items[:a.per_chain]
        base, _ = ladder.CHAINS[chain]
        env = ladder.make_env(base, ["left", "right", "wrist"], depth=True)
        for seed, k, f in items:
            env.rng = np.random.default_rng(seed)
            obs = env.reset()
            steps, why = ladder.build_chain(env, chain, obs)
            if steps is None or k >= len(steps):
                continue
            z = np.load(f)
            env.sim.set_state_from_flattened(z["state"])
            obs = ladder.refresh(env)
            step = steps[k]
            view = ladder.step_env(env, step)
            grader = Grader(view, step.task, success=step.check)
            ps = plan(step.task)
            row = {"chain": chain, "seed": seed, "k": k, "task": step.task, "sentence": step.sentence,
                   "scripted": ps["order"]}
            try:
                agent.begin_step(env, obs, step, grader, ps)
                pl = agent.plan(env, obs, step, ps, []) or []
            except Exception as e:                       # a server or parse failure is a result too
                row.update(error=f"{type(e).__name__}: {e}"[:200])
                out.write(json.dumps(row) + "\n"); out.flush()
                continue
            q = np.asarray(obs["robot0_base_quat"], float)
            dir_ok = {}
            for it in pl:
                n = it["primitive"]
                if n in ("pull", "push", "turn", "lift"):
                    tgt, goal = oracle_points(view, step.task, grader, n, ps, obs)
                    if goal is not None:
                        truth = nearest_word(R.from_quat(q).inv().apply(np.asarray(goal) - np.asarray(tgt)))
                        dir_ok[n] = {"llm": it.get("direction"), "truth": truth, "ok": it.get("direction") == truth}
            row.update(plan=[it["primitive"] for it in pl], plan_full=pl,
                       plan_eq_scripted=[it["primitive"] for it in pl] == list(ps["order"]),
                       directions=dir_ok, point_info=agent.point_info, calls=agent.calls)
            out.write(json.dumps(row) + "\n"); out.flush()
            print(json.dumps({k2: row[k2] for k2 in ("chain", "seed", "k", "task", "plan", "plan_eq_scripted")}),
                  flush=True)


if __name__ == "__main__":
    main()
