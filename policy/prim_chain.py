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
import json
import os
import time
from pathlib import Path

from policy import ladder
from policy.prim_eval import Grader, plan_stats, run_primitive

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


def prim_segment(env, runner, step, obs: dict, budget: int, gated: bool, execute: int = 8):
    """ladder.run_segment's contract: returns (passed_at_end, ever, steps, obs, model_seconds)."""
    from policy.data import task_quantiles
    agent = AGENT.get("agent")
    if agent is None:
        from policy.prim_agent import Agent
        agent = AGENT["agent"] = Agent("script", "oracle")
    view = ladder.step_env(env, step)
    ps = plan(step.task)
    grader = Grader(view, step.task, success=step.check)
    runner.env = env
    runner.quant = task_quantiles(runner.stats, step.task)
    agent.begin_step(env, obs, step, grader, ps)
    step_log, step0 = None, None
    if ladder._SLOG["on"]:      # D85 (--state-log): one state log for the whole chain step, labelled by ladder.main
        from policy.state_log import RoboCasaStateLog
        step_log, step0 = RoboCasaStateLog(view, step.task), env.step
        ladder.mark_handover(step_log)
        step_log.budget_no_close = 0
        ladder._SLOG["logs"].append((step.task, step_log, budget))

        def _stl(a, _s=step0):
            o = _s(a)
            step_log.step(float(a[6]))
            return o
        env.step = _stl
    try:
        return _prim_loop(env, runner, step, obs, budget, gated, execute, agent, view, ps, grader, step_log)
    finally:
        if step_log is not None:
            env.step = step0


def _prim_loop(env, runner, step, obs, budget, gated, execute, agent, view, ps, grader, step_log):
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
            if step_log is not None:
                step_log.T = None if tgt is None else list(tgt)
            hit: list = []
            tm = time.time()
            slog, st0 = None, None
            if os.environ.get("RUA_STATE_LOG"):     # D82/D83 (grading only): one state log per primitive run
                from policy.state_log import RoboCasaStateLog
                slog, st0 = RoboCasaStateLog(view, step.task), env.step
                slog.T = None if tgt is None else list(tgt)

                def _sl(a, _s=st0):
                    o = _s(a)
                    slog.step(float(a[6]))
                    return o
                env.step = _sl
            try:
                obs, r = run_primitive(env, runner, grader, name, tgt, goal, obs, b, execute=execute, success_any=hit)
            finally:
                if slog is not None:
                    env.step = st0
            if slog is not None:
                lab = slog.label(b, r["steps"], bool(r["ok"]))
                with open(os.environ["RUA_STATE_LOG"], "a") as fh:
                    fh.write(json.dumps({"seed": ladder._STATE_SEED.get("seed"), "chain_task": step.task,
                                         "primitive": name, "ok": r["ok"], "steps": r["steps"], "budget": b,
                                         "T": None if tgt is None else [float(x) for x in tgt], **lab}) + "\n")
            if step_log is not None and name == "grasp" and not r["ok"] and r["steps"] >= b:
                # D85 (4a): the grasp primitive used its whole 1.5 x p90 budget without one close command
                if not any(g > 0 for g in step_log.rec["grip"][-r["steps"]:]):
                    step_log.budget_no_close = getattr(step_log, "budget_no_close", 0) + 1
            ms += time.time() - tm
            t += r["steps"]
            attempt.append({"primitive": name, "done": r["ok"], "steps": r["steps"]})
            trail.append(f"{name}:{r['ok']}:{r['steps']}")
            if os.environ.get("RUA_PRIM_TRACE"):      # failure diagnosis: why each primitive ended
                print("PRIM_TRACE " + json.dumps({"task": step.task, "primitive": name, "done_rule_fired": r["ok"],
                      "steps": r["steps"], "budget": r["budget"], "end_eef_target_cm": r["end_eef_target_cm"],
                      "end_obj_goal_cm": r["end_obj_goal_cm"], "touching": r["touching"],
                      "min_reach_cm": r["min_dist_cm"], "task_success": int(bool(step.check(env)))}), flush=True)
            if any(hit) or step.check(env):
                ever = True
                if gated:
                    break
        history.append(attempt)
        if t >= budget:
            break
    print(f"prim_chain[{agent.name}] {step.task}: {' '.join(trail)} -> {int(bool(step.check(env)))}", flush=True)
    return bool(step.check(env)), ever, t, obs, ms


AGENT: dict = {}


def main() -> None:
    import argparse
    import sys
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--order", default="script", choices=("script", "llm"), help="who orders the primitives")
    ap.add_argument("--targets", default="oracle", choices=("oracle", "pointer"), help="where targets come from")
    ap.add_argument("--prim-pointer", default="", help="pointing model checkpoint (--targets pointer)")
    ap.add_argument("--llm-url", default=None, help="OpenAI-compatible base URL (default runs/vlm_server.txt)")
    ap.add_argument("--llm-model", default="vlm")
    ap.add_argument("--agent-log", default="", help="JSONL of every plan (default next to --out)")
    a, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    from policy.prim_agent import Agent
    out = next((rest[i + 1] for i, x in enumerate(rest) if x == "--out"), "prim_chain.csv")
    AGENT["agent"] = Agent(a.order, a.targets, a.prim_pointer, a.llm_url, a.llm_model,
                           a.agent_log or out.replace(".csv", "_agent.jsonl"))
    ladder.run_segment = prim_segment          # run_chain resolves run_segment at call time
    if os.environ.get("RUA_PRIM_VIDEO"):
        _video_hooks(Path(os.environ["RUA_PRIM_VIDEO"]), next((rest[i + 1] for i, x in enumerate(rest)
                                                              if x == "--chain"), "chain"))
    ladder.main()


def _video_hooks(vdir: Path, chain: str, every: int = 2) -> None:
    """Failure notes (Adi, Dec 2): one mp4 per episode, <chain>_seed<seed>_<ok|fail>.mp4, camera images every 2nd
    step. The episode seed is taken from ladder's torch.manual_seed(seed) call at each episode start."""
    import numpy as np
    import torch
    vdir.mkdir(parents=True, exist_ok=True)
    cur = {"seed": None, "frames": [], "t": 0}
    ms = torch.manual_seed

    def manual_seed(s):
        cur.update(seed=int(s), frames=[], t=0)
        return ms(s)
    torch.manual_seed = manual_seed
    mk = ladder.make_env

    def make_env(*a, **k):
        env = mk(*a, **k)
        step = env.step

        def wrapped(action):
            out = step(action)
            cur["t"] += 1
            if cur["t"] % every == 0:
                obs = out[0]
                ims = [np.asarray(obs[k_]) for k_ in sorted(obs) if k_.endswith("_image")]
                if ims:
                    cur["frames"].append(np.concatenate([im[::-1] for im in ims], axis=1))
            return out
        env.step = wrapped
        return env
    ladder.make_env = make_env
    rc = ladder.run_chain

    def run_chain(env, *a, **k):
        obs, r = rc(env, *a, **k)
        try:
            import imageio
            ok = all(bool(x) for x in r.get("succ", [])) and len(r.get("succ", [])) > 0
            if cur["frames"]:
                imageio.mimsave(vdir / f"{chain}_seed{cur['seed']}_{'ok' if ok else 'fail'}.mp4", cur["frames"], fps=10)
        except Exception as e:      # a video must never break the run
            print("video save failed:", e, flush=True)
        cur["frames"] = []
        return obs, r
    ladder.run_chain = run_chain


if __name__ == "__main__":
    main()
