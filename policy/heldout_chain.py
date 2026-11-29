"""Two-step chain with an unseen object: pick the held-out object to the cabinet, then open a drawer.

Standing orders ("Explore aggressively"): unseen objects inside multi-step tasks. The scene is a
PickPlaceCounterToCabinet demo scene whose target category is held out of training (split v2 val half,
`objsplit2_val.json`; the test half stays locked), or, for the seen-object rows, a stock scene from a seed
whose target is not held out and not a near-twin. The chain:

  step 1  PickPlaceCounterToCabinet  the scene's own task; the held-out object is the pick target.
          Check: the env's own _check_success.
  step 2  OpenDrawer                 the nearest top drawer (closed after reset), as in policy/ladder.py
          ("cab" chain, step 3). Check: every drawer joint >= 0.95 open (stock ManipulateDrawer).

Both steps run on smoke-task checkpoints (PickPlaceCounterToCabinet, OpenDrawer, TurnOnMicrowave) and on
18-task checkpoints. Commands are scripted (no agent): each step gets the perfect command of its atomic task,
built at the step's start from simulator state (points_2d: the object centre and the cabinet interior for
step 1, the drawer handle nearest the gripper for step 2; sentence: the scene's sentence, then the ladder's
drawer sentence). Ground truth is used for the commands (the stand-in for a strong agent) and for grading.

Modes:
  gated   step 2's command is sent the moment step 1's check passes; the chain stops at a failed step.
  alone2  step 2 alone from the start pose (pick not done): the denominator of the seam factor.
Seen rows: stock scenes from seeds seed0..seed0+episodes-1; a scene whose target is held out (or a near-twin)
or that has no top drawer within 1.5 m is written with valid=0 and not run.
Step 1 alone is the ordinary held-out evaluation (policy/eval.py --demo-scenes), already scored.

    python -m policy.heldout_chain --ckpt CKPT --scenes val --out x.csv [--drop name] [--point-error-cm 3]
    python -m policy.heldout_chain --ckpt CKPT --scenes seen --episodes 50 --out x.csv
    python -m policy.heldout_chain --probe --scenes val       # scene validity and drawer distances only
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from policy import paths, sim

BASE = "PickPlaceCounterToCabinet"
SPLITS = Path(os.environ.get("RUA_SPLITS", "/nfs/roberts/scratch/pi_dr877/ak3288/splits"))
COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction",
        "mode", "scenes", "demo_episode", "object_cat", "valid", "invalid_reason", "command_mode", "point_error_cm",
        "step_success", "step_steps", "drawer", "drawer_dist", "drawer_shut0", "model_seconds"]


def held_out_names(full: Path) -> set[str]:
    """Held-out categories and their near-twins (objsplit2_full.json "banned_from_training")."""
    d = json.loads(full.read_text())
    out = set(d["banned_from_training"]) | set(d["heldout_categories"])
    return out


MAX_DIST = 1.5          # the drawer must be within this many metres of the robot base (as policy/ladder.py)


def _base_pos(obs: dict) -> np.ndarray:
    return np.asarray(obs["robot0_base_pos"], float)


def nearest_top_drawer(env, obs):
    """Nearest top drawer to the robot base (copied from policy/ladder.py _nearest, kind "drawer")."""
    from robocasa.models.fixtures import FixtureType
    from robocasa.models.fixtures.cabinets import Drawer
    from robocasa.models.fixtures.fixture_utils import fixture_is_type
    bp = _base_pos(obs)
    best, bd = None, 1e9
    for fx in env.fixtures.values():
        if isinstance(fx, Drawer) and fixture_is_type(fx, FixtureType.TOP_DRAWER):
            d = float(np.linalg.norm((np.asarray(fx.pos, float) - bp)[:2]))
            if d < bd:
                best, bd = fx, d
    return best, bd


def drawer_sentence(obs: dict, fx) -> str:
    """Stock ManipulateDrawer wording: the drawer's side of the robot (as policy/ladder.py)."""
    from scipy.spatial.transform import Rotation as R
    q = np.asarray(obs["robot0_base_quat"], float)
    y = R.from_quat(q).inv().apply(np.asarray(fx.pos, float) - _base_pos(obs))[1]
    return f"Open the {'left' if y > 0 else 'right'} drawer."


def drawer_open(env, fx) -> bool:
    return all(v >= 0.95 for v in fx.get_door_state(env=env).values())


def refresh(env) -> dict:
    env.sim.forward()
    if hasattr(env, "update_state"):
        env.update_state()
    return env._get_observations(force_update=True)


def target_cat(env) -> str:
    from policy.label_commands import ep_names
    return ep_names(env.get_ep_meta())["objects"].get("obj", "")


def drawer_command_env(env, fx):
    """simlib.truth.target_part looks the OpenDrawer part up as env.drawer; point it at the chain's drawer."""
    env.drawer = fx


def run_step(env, runner, task: str, text: str, check, budget: int, opts: dict, rng, execute: int = 8):
    """Send the step's command, run until the check passes or the budget ends. Returns (ok, steps, obs, ms, text)."""
    cmd = runner.set_task(task, text, env=env, cmd_opts=opts, rng=rng)
    obs = env._get_observations(force_update=True)
    t, ms = 0, 0.0
    while t < budget:
        tm = time.time()
        chunk = runner.act(obs)
        ms += time.time() - tm
        for a in sim.lerobot_to_env_action(chunk[:execute]):
            obs, _, _, _ = env.step(a)
            t += 1
            if check(env):
                return True, t, obs, ms, cmd.get("text", text)
            if t >= budget:
                break
    return False, t, obs, ms, cmd.get("text", text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--scenes", default="val", choices=["val", "seen"],
                    help="val: objsplit2_val.json demo scenes (held-out targets); seen: stock scenes, target seen")
    ap.add_argument("--mode", default="gated", choices=["gated", "alone2"])
    ap.add_argument("--episodes", type=int, default=0, help="seen: number of valid scenes; val: cap (0 = all)")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--drop", default="", choices=["", "name"], help="step 1: drop the object name")
    ap.add_argument("--point-error-cm", type=float, default=0.0, help="both steps: shift command points")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()

    import torch
    runner = None
    if not args.probe:
        from policy.eval import PolicyRunner
        runner = PolicyRunner(args.ckpt, device=args.device)
    ds = paths.task_dir(BASE)
    cams = None if args.probe else sorted(set(runner.cams) | {"left", "right"})
    env = sim.make_env(ds, cams=cams, size=256, render=bool(cams))
    held = held_out_names(SPLITS / "objsplit2_full.json")
    if args.scenes == "val":
        eps = json.loads((SPLITS / "objsplit2_val.json").read_text())[BASE]
        if args.episodes:
            eps = eps[:args.episodes]
        items = [(i, args.seed0 + i, ep) for i, ep in enumerate(eps)]
    else:       # stock scenes; scenes with a held-out target or no drawer are recorded as valid=0
        items = [(i, args.seed0 + i, None) for i in range(args.episodes or 50)]
    items = [it for it in items if it[0] % args.nshards == args.shard]
    step_ckpt = ""
    if args.ckpt:
        import re
        m = re.search(r"ckpt_(\d+)", args.ckpt)
        step_ckpt = str(int(m.group(1))) if m else ""
    run_id = args.note or (Path(args.ckpt).parent.name if args.ckpt else "probe")
    commit = paths.code_commit()
    w = f = None
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        f = open(out, "a", newline="")
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new:
            w.writeheader()
    H1, H2 = paths.horizon(BASE), paths.horizon("OpenDrawer")
    for i, seed, ep in items:
        t0 = time.time()
        torch.manual_seed(seed)
        if ep is not None:
            obs = sim.reset_to_episode(env, ds, ep)
        else:
            env.rng = np.random.default_rng(seed)
            obs = env.reset()
        cat = target_cat(env)
        row = dict(task="chain_heldout_cab_drawer", episode=i, seed=seed, llm_calls=0, input_tokens=0,
                   output_tokens=0, cost_usd=0, code_commit=commit, checkpoint_step=step_ckpt,
                   format=runner.format if runner else "", run_id=run_id, mode=args.mode, scenes=args.scenes,
                   demo_episode="" if ep is None else ep, object_cat=cat, point_error_cm=args.point_error_cm,
                   command_mode=("drop_name" if args.drop else "perfect") if runner and runner.format != "sentence"
                   else "sentence", valid=1, invalid_reason="")
        why = ""
        if args.scenes == "seen" and cat in held:
            why = f"target {cat} is held out or a near-twin"
        elif args.scenes == "val" and cat not in held:
            why = f"val target {cat} not in the held-out list"
        fx, d = nearest_top_drawer(env, obs)
        if not why and (fx is None or d > MAX_DIST):
            why = f"no top drawer within {MAX_DIST} m ({d:.2f})"
        if why:
            row.update(valid=0, invalid_reason=why, success=0, steps=0, seconds=round(time.time() - t0, 2))
            print(json.dumps({k: row[k] for k in ("episode", "demo_episode", "object_cat", "invalid_reason")}),
                  flush=True)
            if w:
                w.writerow(row); f.flush()
            continue
        fx.close_door(env=env)
        obs = refresh(env)
        shut0 = int(not drawer_open(env, fx))
        dsent = drawer_sentence(obs, fx)
        row.update(drawer=fx.name, drawer_dist=round(d, 2), drawer_shut0=shut0)
        if args.probe:
            row.update(success=0, steps=0, seconds=round(time.time() - t0, 2), instruction=dsent)
            print(json.dumps({k: row[k] for k in ("episode", "demo_episode", "object_cat", "drawer", "drawer_dist",
                                                  "drawer_shut0", "instruction")}), flush=True)
            if w:
                w.writerow(row); f.flush()
            continue
        lang = env.get_ep_meta().get("lang", "")
        opts1 = dict(point_error_cm=args.point_error_cm, drop=args.drop)
        opts2 = dict(point_error_cm=args.point_error_cm)
        drawer_command_env(env, fx)
        steps = []
        if args.mode == "gated":
            steps.append((BASE, lang, lambda e: bool(e._check_success()), H1, opts1))
        steps.append(("OpenDrawer", dsent, lambda e: drawer_open(e, fx), H2, opts2))
        succ, nst, texts, ms = [], [], [], 0.0
        for k, (task, text, check, budget, opts) in enumerate(steps):
            ok, n, obs, m, used = run_step(env, runner, task, text, check, budget, opts,
                                           np.random.default_rng(seed + 7 + 100 * k))
            succ.append(int(ok)); nst.append(n); texts.append(used); ms += m
            if not ok:
                break
        row.update(success=int(len(succ) == len(steps) and all(succ)), steps=sum(nst),
                   seconds=round(time.time() - t0, 2), model_seconds=round(ms, 2),
                   step_success=",".join(map(str, succ)), step_steps=",".join(map(str, nst)),
                   instruction=" | ".join(texts))
        print(json.dumps({k: row[k] for k in ("episode", "demo_episode", "object_cat", "mode", "step_success",
                                              "step_steps", "seconds")}), flush=True)
        if w:
            w.writerow(row); f.flush()
    env.close()
    if f:
        f.close()


if __name__ == "__main__":
    main()
