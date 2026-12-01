"""run_skill: run the trained policy on a live RoboCasa env until it stops (E4).

    status = run_skill(env, "Open the left drawer.", max_seconds=30, checkpoint=CKPT)

Stops on the first of: the simulator's success check (see the note below),
`max_seconds` of robot time (20 control steps per second), or `max_steps`.
Returns a status dict and the final camera images (dataset orientation).

Load order: call `_runner(checkpoint, device)` before building the env. On the Mac, loading the
model after the env has been hard-reset twice corrupts every later render (Nov 27). The result
carries `img_rowdiff` (mean change between neighbouring pixel rows: about 6 clean, 25+ corrupt).

Note on stopping: the policy has no learned "done" output yet, so by default the
skill stops when `env._check_success()` turns true. That is simulator ground
truth: it is used here only to stop the skill, and the returned dict keeps it
under `grading_only`, which the agent-facing tool must not show the LLM. Pass
`stop_on_success=False` for a skill that runs to its time limit. A learned done
output is in the backlog (docs/first_runs_plan.md, Part L).
"""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np

from policy import sim

CONTROL_HZ = 20


@lru_cache(maxsize=4)
def _runner(checkpoint: str, device: str):
    from policy.eval import PolicyRunner
    return PolicyRunner(checkpoint, device=device)


def default_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def run_skill(env, instruction: str, max_seconds: float = 30.0, checkpoint: str = "", task: str | None = None,
              command: dict | None = None, max_steps: int | None = None, execute: int = 8,
              stop_on_success: bool = True, device: str | None = None, obs: dict | None = None,
              on_step=None, stop_check=None, stats_subtask: str | None = None,
              stats_skill: str | None = None, home=None) -> dict:
    """Run one skill. `task` picks the normalization stats (defaults to the env's class name).

    Composite scenes: `stats_subtask` (the demo's subtask name, scripted chains) or `stats_skill` (the agent's
    skill name) switch stage 1 to the checkpoint's per-subtask composite statistics when it has them
    (norm_stats.json `segment_stats`, or RUA_SEG_STATS); otherwise `task`'s statistics are used, as before.

    `command`: for formats other than `sentence`, a dict with `kv_text`, `grasp_world`,
    `place_world` (world-frame points or None) and `has` (two booleans), e.g. from the agent's
    lifted pixels. For `sentence` checkpoints only `instruction` is used.

    `home` (default None: off, behaviour unchanged): before the first chunk, drive the arm to the task's demo
    frame-0 pose (policy/homing.py) with the env's arm controller. True, or a dict of `homing.drive_home`
    options (grip, lift, max_steps). The steps it costs are in the result (`home`, `home_steps`), not in
    `steps` / `robot_seconds`, which stay the policy's own.
    """
    t0 = time.time()
    runner = _runner(checkpoint, device or default_device())
    task = task or type(env).__name__
    if runner.format == "sentence":
        runner.set_task(task, instruction)
    elif runner.format == "sentence_goal":
        # the sentence, plus a goal base pose (x, y, yaw, world frame) in command["goal_world"] when given
        from policy.data import task_quantiles
        runner.quant = task_quantiles(runner.stats, task)
        runner.cmd = {"goal_world": (command or {}).get("goal_world")}
        runner.env = env
        runner.policy.set_instruction(instruction)
    else:
        from policy.data import task_quantiles
        if command is None:
            raise ValueError(f"checkpoint format {runner.format!r} needs a `command` dict")
        runner.quant = task_quantiles(runner.stats, task)
        runner.cmd = command
        runner.env = env
        runner.policy.set_instruction(command["kv_text"])
    stats_used = ""
    if stats_subtask or stats_skill:
        stats_used = runner.use_subtask_stats(subtask=stats_subtask, skill=stats_skill)
    stats_used = stats_used or f"atomic:{task}"
    if obs is None:
        obs = env._get_observations(force_update=True)
    home_res = None
    if home:
        from policy import homing
        hopts = dict(home) if isinstance(home, dict) else {}
        box = {"obs": obs}

        def _hstep(a12):
            box["obs"] = env.step(sim.lerobot_to_env_action(a12))[0]
            return True
        home_res = homing.drive_home(_hstep, lambda: sim.state16(box["obs"]), homing.home_pose(task), **hopts)
        obs = box["obs"]
    limit = int(max_seconds * CONTROL_HZ)
    if max_steps is not None:
        limit = min(limit, max_steps)
    steps, success, reason, model_s = 0, False, "max_seconds", 0.0
    while steps < limit:
        tm = time.time()
        chunk = runner.act(obs)
        model_s += time.time() - tm
        if stop_check is not None:
            why = stop_check(obs, chunk, steps)
            if why:
                reason = why
                break
        for a in sim.lerobot_to_env_action(chunk[:execute]):
            obs, _, _, _ = env.step(a)
            steps += 1
            if on_step is not None:
                on_step(env, steps)          # grading hooks only (e.g. composite subtask labeler)
            if env._check_success():
                success = True
                if stop_on_success:
                    break
            if steps >= limit:
                break
        if success and stop_on_success:
            reason = "success_check"
            break
    if max_steps is not None and steps >= max_steps and reason in ("max_seconds", "max_steps"):
        reason = "max_steps"
    imgs = {c: sim.images(obs, [c])[0] for c in ("left", "right", "wrist")
            if f"{sim.CAMERAS[c]}_image" in obs}
    rowdiff = float(np.abs(np.diff(sim.images(obs, ["left"])[0].astype(np.int16), axis=0)).mean())
    return {"status": "stopped", "reason": reason, "img_rowdiff": round(rowdiff, 1), "robot_seconds": steps / CONTROL_HZ, "steps": steps,
            "wall_seconds": round(time.time() - t0, 2), "model_seconds": round(model_s, 2),
            "images": imgs, "obs": obs, "stats": stats_used, "home": home_res,
            "home_steps": home_res["home_steps"] if home_res else 0, "grading_only": {"success": bool(success)}}
