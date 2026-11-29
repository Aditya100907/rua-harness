"""Seam factor measured directly on composite tasks (PROPOSALS item 5, Nov 29).

For a composite demo with per-frame subtask labels (`composite.subtask_segments`), and a stage k whose
success has a check (the per-stage flags of `composite.progress`, privileged state, grading only):

  (a) demo start:  set the simulator to the demo's own state at the start of subtask k, run subtask k
                   with run_skill (budget 1.5 x the demo segment, as policy.composite), check stage k;
  (b) own start:   set the simulator to the demo's state at the start of subtask k-1, run subtask k-1,
                   check stage k-1, then run subtask k from wherever the policy left the scene, check k.

Seam factor for the pair (k-1, k) = P(stage k | (b), stage k-1 succeeded) / P(stage k | (a)).
The gripper's internal ramp is set to the demo's last gripper command at each mid-demo start.

One CSV row per (task, demo episode, k, start): stage flag before and after the run, steps.

    python -m policy.seam --ckpt CKPT --tasks KettleBoiling --episodes 50 --out results/x.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np

from policy import paths, sim
from policy.composite import (atomic_for, composite_dir, get_labeler_for, progress, reset_composite,
                              subtask_segments)

# per segment index: the progress flag that segment should make true (None: no check)
STAGE_FLAGS = {
    "PrepareCoffee": ["lifted", "placed", "pressed"],
    "KettleBoiling": ["lifted", "on_burner", "burner_on"],
    "WashLettuce": ["water_on", "lifted", "under_water"],
    "DeliverStraw": ["drawer_open", "lifted", None, "in_cup"],
    "StackBowlsCabinet": ["smaller_lifted", "smaller_in_cab", "larger_lifted", "stacked"],
}

COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction", "k", "start", "flag",
        "flag_before", "prev_flag", "prev_steps", "seg_len", "budget_steps", "progress_after", "oracle"]


def flags(s: str) -> dict:
    return {kv.split("=")[0]: kv.split("=")[1] == "1" for kv in s.split() if "=" in kv}


def set_demo_state(env, ds: Path, ep: int, t: int) -> dict:
    """Mid-demo start: the demo's flattened simulator state at frame t, gripper ramp from its last command."""
    states, _, _ = sim.episode_extras(ds, ep)
    env.sim.set_state_from_flattened(states[t])
    env.sim.forward()
    if t > 0:
        g = float(sim.episode_actions(ds, ep)[t - 1][11])
        for r in env.robots:
            for gm in (r.gripper.values() if isinstance(r.gripper, dict) else [r.gripper]):
                if hasattr(gm, "current_action"):
                    gm.current_action = np.full_like(np.asarray(gm.current_action, dtype=float), 1.0 if g > 0 else -1.0)
    if hasattr(env, "update_state"):
        env.update_state()
    return env._get_observations(force_update=True)


def run_segment(env, labeler, obs, sgm: dict, ckpt: str, slack: float = 1.5) -> tuple[dict, str, str, int]:
    from policy.run_skill import run_skill
    hist = []
    hook = (lambda e, t: hist.append(labeler.per_step(e, t)))
    hist.append(labeler.per_step(env, 0))
    before = progress(labeler, hist, env)
    at = atomic_for(sgm["name"], sgm["lang"])
    r = run_skill(env, sgm["lang"], max_seconds=slack * sgm["len"] / 20, checkpoint=ckpt, task=at, obs=obs,
                  on_step=hook)
    return r, before, progress(labeler, hist, env), r["steps"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(STAGE_FLAGS))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--start-ep", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import json
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    from policy.run_skill import _runner, default_device
    _runner(args.ckpt, default_device())          # load before the env (run_skill's load-order note)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["task"], int(r["episode"])) for r in csv.DictReader(open(out))}
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if new:
        w.writeheader()
    ck = Path(args.ckpt)
    base = dict(seed=-1, llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0, code_commit=paths.code_commit(),
                checkpoint_step=int(ck.stem.split("_")[-1]), format="sentence", run_id=ck.parent.name,
                oracle="privileged_stage_flags")
    for task in args.tasks:
        ds = composite_dir(task)
        cfg_p = ck.parent / "config.json"
        ck_cams = json.loads(cfg_p.read_text()).get("cams", ["left", "right"]) if cfg_p.exists() else ["left", "right"]
        env = sim.make_env(ds, cams=list(dict.fromkeys(list(ck_cams) + ["left", "right"])))
        fl = STAGE_FLAGS[task]
        for ep in range(args.start_ep + args.shard, args.start_ep + args.episodes, args.nshards):
            if (task, ep) in done:
                continue
            t_ep = time.time()
            segs = [g for g in subtask_segments(ds, ep) if not re.search(r"task complete", g["lang"], re.I)]
            rows = []
            for k, sgm in enumerate(segs):
                if k >= len(fl) or fl[k] is None:
                    continue
                # (a) start of subtask k from the demo's own state
                t0 = time.time()
                reset_composite(env, ds, ep)
                lab = get_labeler_for(env)
                obs = set_demo_state(env, ds, ep, sgm["start"])
                r, before, after, n = run_segment(env, lab, obs, sgm, args.ckpt)
                rows.append(dict(k=k, start="demo", flag=fl[k], flag_before=int(flags(before).get(fl[k], False)),
                                 success=int(flags(after).get(fl[k], False)), steps=n, seg_len=sgm["len"],
                                 budget_steps=int(1.5 * sgm["len"]), progress_after=after, instruction=sgm["lang"],
                                 seconds=round(time.time() - t0, 1)))
                # (b) subtask k-1 from the demo's state, then subtask k from where the policy left it
                if k == 0 or fl[k - 1] is None:
                    continue
                t0 = time.time()
                prev = segs[k - 1]
                reset_composite(env, ds, ep)
                lab = get_labeler_for(env)
                obs = set_demo_state(env, ds, ep, prev["start"])
                rp, _, after_p, n_p = run_segment(env, lab, obs, prev, args.ckpt)
                prev_ok = int(flags(after_p).get(fl[k - 1], False))
                # same labeler setup (fixtures and receptacles do not move); fresh history for stage k
                r, before, after, n = run_segment(env, lab, rp["obs"], sgm, args.ckpt)
                rows.append(dict(k=k, start="own", flag=fl[k], flag_before=int(flags(before).get(fl[k], False)),
                                 prev_flag=prev_ok, prev_steps=n_p,
                                 success=int(flags(after).get(fl[k], False)), steps=n, seg_len=sgm["len"],
                                 budget_steps=int(1.5 * sgm["len"]), progress_after=after, instruction=sgm["lang"],
                                 seconds=round(time.time() - t0, 1)))
            for rr in rows:
                w.writerow(dict(task=task, episode=ep, **base, **rr))
            f.flush()
            print(task, ep, " ".join(f"k{r['k']}{r['start'][0]}={r['success']}" + (f"(p{r['prev_flag']})" if r['start'] == 'own' else "")
                                     for r in rows), f"{time.time() - t_ep:.0f}s", flush=True)
        env.close()
    f.close()


if __name__ == "__main__":
    main()
