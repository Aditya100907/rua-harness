"""Multi-step chains built from primitives (policy/ladder.py chains, primitive policy).

Same chains, scenes, seeds, seam rule and base placement as policy/ladder.py; only the step runner changes. Each
chain step (a RoboCasa task on the chain's chosen fixture) runs as that task's usual primitive order from the
training labels (e.g. reach, grasp, pull for a drawer), with simulator targets for each primitive (the oracle
agent, policy/prim_eval.oracle_points) and no reset between primitives or steps. A primitive ends when its own
rule holds (prim_eval.Grader) or after 1.5 x its training p90 length. If the order finishes and the step's check
has not passed, the order restarts from reach, until the step's budget (the same per-task horizon the whole-task
policy gets) is spent. The step passes when the chain's own check for it holds (fixture open, faucet on, object
placed).

    python -m policy.prim_chain --ckpt CKPT --chain cab --mode gated_home_base_oracle2 \
        --starts-file policy/ladder_starts_v2.json --seed0 2000 --episodes 395 --out results/x.csv
All policy.ladder arguments apply; set RUA_DRIVE_TUCK=-0.10,0,-0.25 for the paper's seam rule.
"""
import time

from policy import ladder
from policy.prim_eval import Grader, oracle_points, plan_stats, run_primitive

_PLANS: dict = {}
PRIM_HOLDOUT = 50


def plan(task: str) -> dict:
    if task not in _PLANS:
        from policy import paths
        from policy.extract_frames import episode_lengths
        from policy.primitives import load_segments
        labels = load_segments(task, None)
        n = len(episode_lengths(paths.task_dir(task)))
        _PLANS[task] = plan_stats(task, {e: s for e, s in labels.items() if e < n - PRIM_HOLDOUT})
    return _PLANS[task]


class OracleAgent:
    """Scripted order (the task's usual primitive order from the training labels), simulator targets."""
    name = "oracle"

    def begin_step(self, env, obs, step, grader, ps):
        pass

    def plan(self, env, obs, step, ps, history) -> list[dict] | None:
        return [{"primitive": n} for n in ps["order"]] if len(history) < 50 else None

    def points(self, env, view, obs, step, grader, ps, item):
        return oracle_points(view, step.task, grader, item["primitive"], ps, obs)


def prim_segment(env, runner, step, obs: dict, budget: int, gated: bool, execute: int = 8):
    """ladder.run_segment's contract: returns (passed_at_end, ever, steps, obs, model_seconds)."""
    from policy.data import task_quantiles
    agent = AGENT["agent"]
    view = ladder.step_env(env, step)
    ps = plan(step.task)
    grader = Grader(view, step.task, success=step.check)
    runner.env = env
    runner.quant = task_quantiles(runner.stats, step.task)
    agent.begin_step(env, obs, step, grader, ps)
    t, ever, ms, trail, history = 0, False, 0.0, [], []
    while t < budget and not (gated and ever):
        items = agent.plan(env, obs, step, ps, history)
        if not items:
            break
        attempt = []
        for item in items:
            name = item["primitive"]
            b = int(min(1.5 * ps["p90"].get(name, 60), budget - t))
            if b <= 0:
                break
            tgt, goal = agent.points(env, view, obs, step, grader, ps, item)
            hit: list = []
            tm = time.time()
            obs, r = run_primitive(env, runner, grader, name, tgt, goal, obs, b, execute=execute, success_any=hit)
            ms += time.time() - tm
            t += r["steps"]
            attempt.append({"primitive": name, "done": r["ok"], "steps": r["steps"]})
            trail.append(f"{name}:{r['ok']}:{r['steps']}")
            if any(hit) or step.check(env):
                ever = True
                if gated:
                    break
        history.append(attempt)
        if t >= budget:
            break
    print(f"prim_chain[{agent.name}] {step.task}: {' '.join(trail)} -> {int(bool(step.check(env)))}", flush=True)
    return bool(step.check(env)), ever, t, obs, ms


AGENT = {"agent": OracleAgent()}


def main() -> None:
    import argparse
    import sys
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--agent", default="oracle", choices=("oracle", "llm"))
    ap.add_argument("--prim-pointer", default="", help="llm agent: pointing model checkpoint for the targets")
    ap.add_argument("--llm-url", default=None, help="llm agent: OpenAI-compatible base URL (default runs/vlm_server.txt)")
    ap.add_argument("--llm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--llm-log", default="", help="llm agent: JSONL of every call (default next to --out)")
    a, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    if a.agent == "llm":
        from policy.prim_agent import LLMAgent
        out = next((rest[i + 1] for i, x in enumerate(rest) if x == "--out"), "prim_chain.csv")
        AGENT["agent"] = LLMAgent(a.prim_pointer, a.llm_url, a.llm_model, a.llm_log or out.replace(".csv", "_llm.jsonl"))
    ladder.run_segment = prim_segment          # run_chain resolves run_segment at call time
    ladder.main()


if __name__ == "__main__":
    main()
