"""Clean timing probe for agent plus policy (docs/timed_eval.md): one episode at a time, one process, so wall
times are not inflated by parallel episodes. Runs policy/commander/open_model.py's run_episode unchanged and
adds per-episode timers around the pieces it does not log: policy compute inside run_skill, the pointing model,
and the scene build. LLM seconds come from the commander's own counter.

    python scripts/timed_probe.py --ckpt CKPT [--canonicalize] [--pointer PTR] --tasks T ... --seeds 1000 1001 \
        --url $OPENAI_BASE_URL --model Qwen3.8-Flash-Next --api-key-env OPENAI_API_KEY --note NOTE

Settings as the full-system batch (docs/vlm_commander.md): reasoning_effort high, no schema, max 8000 tokens,
3 retries, norm1000 coordinates, 512 images, 6 calls. Writes results/<date>_timed_probe_<note>.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import time
from pathlib import Path

from policy import paths

T = {"policy_model_s": 0.0, "skill_wall_s": 0.0, "skill_steps": 0, "pointer_s": 0.0, "build_s": 0.0}


def patch():
    import policy.run_skill as rs
    import policy.commander.server as sv
    orig_rs, orig_point, orig_init = rs.run_skill, sv.Episode._point, sv.Episode.__init__

    def run_skill(*a, **k):
        r = orig_rs(*a, **k)
        T["policy_model_s"] += float(r.get("model_seconds") or 0)
        T["skill_wall_s"] += float(r.get("wall_seconds") or 0)
        T["skill_steps"] += int(r.get("steps") or 0)
        return r

    def _point(self, *a, **k):
        t = time.time()
        try:
            return orig_point(self, *a, **k)
        finally:
            T["pointer_s"] += time.time() - t

    def __init__(self, *a, **k):
        t = time.time()
        orig_init(self, *a, **k)
        T["build_s"] += time.time() - t

    rs.run_skill, sv.Episode._point, sv.Episode.__init__ = run_skill, _point, __init__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", nargs="+", default=paths.SMOKE_TASKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1000, 1001])
    ap.add_argument("--canonicalize", action="store_true")
    ap.add_argument("--pointer", default="")
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="Qwen3.8-Flash-Next")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--note", required=True)
    a = ap.parse_args()
    patch()
    from policy.commander.open_model import run_episode
    chat_args = dict(url=a.url, model=a.model, max_tokens=8000, timeout=600,
                     api_key=os.environ.get(a.api_key_env, ""), json_schema=None,
                     extra={"reasoning_effort": "high"}, retries=3)
    out = paths.REPO / "results" / f"{dt.date.today()}_timed_probe_{a.note}.csv"
    cols = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
            "code_commit", "condition", "robot_seconds", "llm_seconds", "policy_model_s", "skill_wall_s",
            "skill_steps", "pointer_s", "build_s", "total_s", "n_skill", "agent_status", "omp_threads", "host"]
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    if new:
        w.writeheader()
    root = paths.REPO.parent / "runs" / "timed_probe" / a.note
    import torch
    for task in a.tasks:
        for i, seed in enumerate(a.seeds):
            for k in T:
                T[k] = 0 if isinstance(T[k], int) else 0.0
            torch.manual_seed(seed)
            t0 = time.time()
            r = run_episode(task, seed, a.ckpt, root / f"{task}_{seed}", chat_args, "norm1000", 512, 6, 2400, 2,
                            pointer=a.pointer, canonicalize=a.canonicalize)
            row = dict(task=task, episode=i, seed=seed, code_commit=paths.code_commit(), condition=a.note,
                       total_s=round(time.time() - t0, 2), omp_threads=os.environ.get("OMP_NUM_THREADS", ""),
                       host=os.uname().nodename, **r, **{k: round(v, 2) for k, v in T.items()})
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row.get(k) for k in cols}), flush=True)
    f.close()


if __name__ == "__main__":
    main()
