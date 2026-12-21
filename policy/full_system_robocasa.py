"""Full system v2 on RoboCasa chains (Table 3, docs/full_system_v2.md): the LLM reads one instruction for a 3-step
kitchen chain and picks the steps; the pointer gives each step's targets; the whole-task 3D policy executes; the seam
rule (home, tuck, drive the base, home) runs before every step after the first.

Chains and fixtures are policy/ladder.py's (cab, sink, fix). Two base rows, as Adi asked (Dec 3): oracle base first
(ladder's gated_home_base_oracle2 seam: base goal from the fixture's simulator pose, an upper bound), then perceived
base (gated_home_base_seen2: the pointer and depth find the fixture). Per-step targets: pointer_v1 + depth
(ladder.perceive_step_command), or --oracle-targets (the step's perfect command, a reference row).

As LIBERO v2: a step ends on its own budget (1.2 x p90 of its atomic task's demo length, minus the seam's steps) or when
the whole chain holds; each step's own check is logged for grading and never stops the step; the LLM sees images only.

    python -m policy.full_system_robocasa plan --chain cab --episodes 5 --out x.csv
    python -m policy.full_system_robocasa episode --chain cab --base oracle --ckpt C --pointer P --episodes 1 --video 1 --out x.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from policy import ladder, paths, sim

STEP_MARGIN = 1.2
BUDGET_PCT = 90       # step budget = STEP_MARGIN x this percentile of the task's demo lengths (--budget-pct, --budget-margin)
SEAM_KEYS = ("home_steps", "home_err_cm", "nav_steps", "nav_reason", "nav_err_m", "goal_err_cm", "goal_err_deg",
             "tuck_err_cm", "drive_contacts", "restored", "nav_yaw_err_deg", "n_unstick", "nav_path", "nav_goal",
             "home2_from_cm", "home2_cap", "home2_move_steps", "arm_err_after_drive", "off_goal", "off_after_nav",
             "off_after_home", "home_cap", "home_retry", "home2_retry", "nav_backoff_steps", "home_err0_cm", "home2_err0_cm",
             # base-seen detail (logging; seen_fx_name is grading only)
             "seen_query", "seen_uv", "seen_p", "seen_goal", "seen_fx_name", "seen_fx_cm", "seen_cam", "seen_side",
             "n_cands", "rank", "nf_peak", "facing_ok")
SEAM_MODE = {"oracle": "gated_home_base_oracle2", "seen": "gated_home_base_seen2"}
LLM_CAMS = ("left", "wrist")


def instruction(chain: str, steps: list) -> str:
    """One goal for the whole chain. The skills themselves are offered separately; the order is the LLM's to find
    (cab: the cabinet door starts closed, so it must be opened before the object can go in)."""
    s = {x.task: x.sentence.rstrip(".") for x in steps}
    if chain == "cab":
        pick = s["PickPlaceCounterToCabinet"]
        return f"{pick[0].upper() + pick[1:]}, and leave the drawer open as well."
    if chain == "sink":
        pick = s["PickPlaceSinkToCounter"]
        return f"Run the water, {pick[0].lower() + pick[1:]}, and open the cabinet."
    return "Run the water, then open the cabinet and the drawer."


def plan_ok(chain: str, steps: list, plan: list[str]) -> bool:
    """Gate 1 a: every step named once; cab also needs the door opened before the pick."""
    want = [x.sentence.strip().lower().rstrip(".") for x in steps]
    got = [p.strip().lower().rstrip(".") for p in plan]
    if sorted(got) != sorted(want):
        return False
    if chain == "cab":
        door = next(x.sentence for x in steps if x.task == "OpenCabinet").strip().lower().rstrip(".")
        pick = next(x.sentence for x in steps if x.task == "PickPlaceCounterToCabinet").strip().lower().rstrip(".")
        return got.index(door) < got.index(pick)
    return True


_BUDGET: dict = {}


def step_budget(task: str) -> int:
    if task not in _BUDGET:
        from policy.extract_frames import episode_lengths
        n = episode_lengths(paths.task_dir(task))
        _BUDGET[task] = int(STEP_MARGIN * np.percentile(n, BUDGET_PCT))
    return _BUDGET[task]


SYSTEM = """You control a mobile robot arm in a simulated kitchen by calling skills. Each skill is a short task the
robot was trained on; it runs to its end and then you get new camera images. Skills you can call (use the exact text):
{skills}
Reply with one JSON object only:
{{"thought": "<short>", "plan": ["<skill>", ...], "action": "run_skill" or "done", "skill": "<skill>"}}
"plan" lists the skills still needed to finish the instruction, in order, starting with the one you call now.
"skill" is the skill to call now (the first item of plan). Use "action": "done" when the instruction is finished
(or cannot be finished), with an empty plan. Call only skills that the instruction needs."""


def system_msg(steps: list) -> dict:
    return {"role": "system", "content": SYSTEM.format(skills="\n".join("- " + x.sentence for x in steps))}


def images_msg(obs, text: str, size: int = 256) -> dict:
    from policy.commander.open_model import png_b64
    ims = sim.images(obs, list(LLM_CAMS))
    parts = [{"type": "text", "text": text}]
    for name, im in zip(("front camera", "wrist camera"), ims):
        parts.append({"type": "text", "text": name + ":"})
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(im, size)}})
    return {"role": "user", "content": parts}


def chat_from_args(a, log_path: Path):
    from policy.commander.open_model import Chat, server_url
    return Chat(url=server_url(a.url), model=a.model, max_tokens=a.max_tokens, timeout=600, log_path=log_path,
                api_key=os.environ.get(a.api_key_env, "") if a.api_key_env else "", json_schema=None,
                extra={}, retries=a.retries, retry_budget_s=a.retry_budget)


def ask(chat, messages: list) -> dict:
    from policy.commander.open_model import parse_json
    reply = chat(messages)
    messages.append({"role": "assistant", "content": reply})
    d = parse_json(reply) or {}
    return d if isinstance(d, dict) else {}


def step_by_text(names: dict, text: str):
    """names: the skill text the LLM was given -> Step (fixed at the episode start: a seam drive can rename a drawer's
    side in step.sentence, but the LLM keeps the names it was shown)."""
    t = (text or "").strip().lower().rstrip(".")
    for k, x in names.items():
        if k.strip().lower().rstrip(".") == t:
            return x
    return None


def frame(obs) -> np.ndarray:
    return np.concatenate(list(sim.images(obs, ["left", "wrist"])), axis=1)


def trace_row(obs, step, env) -> tuple:
    """R4 trace, one env step: hand xyz (world), gripper opening (m), and the simulator's step flag (grading only:
    no stop signal reads it)."""
    q = np.asarray(obs["robot0_gripper_qpos"], float)
    return (np.asarray(obs["robot0_eef_pos"], float).copy(), float(abs(q[0] - q[-1])), bool(step.check(env)))


def run_step(env, runner, step, steps: list, obs, budget: int, oracle_targets: bool, frames=None, execute: int = 8,
             trace: dict | None = None):
    """One skill: its command (perfect, then replaced by the pointer's unless oracle_targets), then the policy until
    the budget ends or every chain step holds. Returns obs, steps used, model seconds. With `trace` (R4), every env
    step appends hand xyz, gripper opening and the step flag, and every chunk appends a half-size left+wrist image."""
    ladder.set_step(runner, env, step)
    if not oracle_targets:
        ladder.perceive_step_command(env, runner, obs, step)
    if trace is not None and getattr(runner, "cmd", None) is not None:
        # R4 arm 4 (logging only): the command's grasp/place points (world) as the policy got them, i.e. the
        # pointer's perceived targets unless oracle_targets; NaN where the command has no such point
        has = list(runner.cmd.get("has", [1, 1]))
        for i, k in enumerate(("grasp_world", "place_world")):
            v = runner.cmd.get(k)
            trace[k.replace("_world", "_cmd")] = (np.asarray(v, float).copy() if v is not None and has[i]
                                                  else np.full(3, np.nan))
    t, ms = 0, 0.0
    while t < budget:
        if trace is not None:
            trace["img_t"].append(t); trace["img"].append(frame(obs)[::2, ::2].copy())
        tm = time.time()
        chunk = runner.act(obs)
        ms += time.time() - tm
        for a in sim.lerobot_to_env_action(chunk[:execute]):
            obs, _, _, _ = env.step(a)
            t += 1
            if frames is not None and t % 2 == 0:
                frames.append(frame(obs))
            if trace is not None:
                e, g, c = trace_row(obs, step, env)
                trace["eef"].append(e); trace["grip"].append(g); trace["flag"].append(c)
            if (steps and all(x.check(env) for x in steps)) or t >= budget:
                return obs, t, ms
    return obs, t, ms


def open_out(a, cols):
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=cols + ["code_commit", "note"], extrasaction="ignore")
    if new:
        w.writeheader()
    commit = paths.code_commit()

    class W:
        def writerow(self, row):
            w.writerow(dict(row, code_commit=commit, note=a.note))
            f.flush()
    return W()


def scenes(a, env):
    """Valid chain scenes from seed0 on (ladder's invalid scenes skipped): yields (seed, steps, obs)."""
    if getattr(a, "seeds", ""):
        for seed in (int(x) for x in a.seeds.split(",")):
            env.rng = np.random.default_rng(seed)
            obs = env.reset()
            steps, why = ladder.build_chain(env, a.chain, obs)
            if steps is None:
                print(f"seed {seed} invalid: {why}", flush=True)
                continue
            yield seed, steps, ladder.refresh(env)
        return
    got, seed = 0, a.seed0
    while got < a.episodes and seed < a.seed0 + 20 * max(a.episodes, 1):
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        steps, why = ladder.build_chain(env, a.chain, obs)
        if steps is not None:
            got += 1
            yield seed, steps, ladder.refresh(env)
        else:
            print(f"seed {seed} invalid: {why}", flush=True)
        seed += 1


def cmd_plan(a) -> None:
    base, _ = ladder.CHAINS[a.chain]
    env = ladder.make_env(base, ["left", "right", "wrist"])
    out = open_out(a, ["chain", "seed", "ok", "instruction", "plan", "skill", "action", "seconds", "prompt_tokens",
                       "completion_tokens"])
    for seed, steps, obs in scenes(a, env):
        d = Path(a.epdir) / f"plan_{a.chain}_{seed}"
        d.mkdir(parents=True, exist_ok=True)
        chat = chat_from_args(a, d / "calls.jsonl")
        text = instruction(a.chain, steps)
        r = ask(chat, [system_msg(steps), images_msg(obs, f"Instruction: {text}")])
        plan = r.get("plan") or []
        row = dict(chain=a.chain, seed=seed, ok=int(isinstance(plan, list) and plan_ok(a.chain, steps, plan)),
                   instruction=text, plan=json.dumps(plan), skill=r.get("skill"), action=r.get("action"),
                   seconds=round(chat.seconds, 1), prompt_tokens=chat.prompt_tokens,
                   completion_tokens=chat.completion_tokens)
        out.writerow(row)
        print("PLAN", row, flush=True)


def cmd_episode(a) -> None:
    import torch
    runner, homer, env = _setup_policy(a)
    out = open_out(a, ["chain", "seed", "base", "targets", "step_end", "step_retries", "privileged", "budget_rule", "success", "steps", "robot_seconds", "seconds",
                       "llm_calls", "llm_seconds", "prompt_tokens", "completion_tokens", "n_skill", "skills",
                       "steps_true", "end_reason", "agent_claimed_success", "false_success", "instruction"])
    for k, (seed, steps, obs) in enumerate(scenes(a, env)):
        t0 = time.time()
        torch.manual_seed(seed)
        runner.episode_seed = seed        # GR00T's noise (policy/groot.py) follows the chain seed; unused by ours
        d = Path(a.epdir) / f"ep_{a.chain}_{seed}"
        d.mkdir(parents=True, exist_ok=True)
        for n in ("calls.jsonl", "steps.jsonl"):
            (d / n).unlink(missing_ok=True)
        chat = chat_from_args(a, d / "calls.jsonl")
        text = instruction(a.chain, steps)
        H = int(a.horizon_factor * sum(step_budget(x.task) for x in steps))
        frames = [] if k < a.video else None
        msgs = [system_msg(steps), images_msg(obs, f"Instruction: {text}")]
        names = {x.sentence: x for x in steps}
        t, ran, end = 0, [], "max_calls"
        for _ in range(a.max_calls):
            r = ask(chat, msgs)
            if r.get("action") == "done":
                end = "llm_done"
                break
            step = step_by_text(names, r.get("skill", ""))
            if step is None:
                msgs.append({"role": "user", "content": "That is not one of the skills. Use the exact text."})
                continue
            ladder._STEP_POINTER["log"] = []
            seam = None
            used0 = 0
            if ran:
                obs, hr = homer(env, obs, step)
                used0 = int(hr.get("home_steps", 0) or 0)
                seam = {kk: hr.get(kk) for kk in SEAM_KEYS if kk in hr}
                t += used0
            # --seam-budget full (Adi, Dec 21 chain fix 1, default): every step gets its full budget, the seam's
            # steps count only toward the chain horizon; subtract: the earlier rule (budget minus seam steps, which
            # left some drawer steps 1 step after a 300-step drive)
            if a.seam_budget == "full":
                budget = step_budget(step.task)
            else:
                budget = max(min(step_budget(step.task) - used0, H - t), 1)
            # --step-end check: the step also ends when its own chain check holds (simulator: an oracle done signal,
            # a labelled reference row like --oracle-targets); default budget: only the budget or the whole chain
            obs, used, ms = run_step(env, runner, step, [step] if a.step_end == "check" else steps, obs, budget,
                                     a.oracle_targets, frames, execute=a.execute)
            t += used
            tries = 1
            # --step-retries (privileged: the simulator check decides a step failed): home the arm and run the same
            # step again, at most N more times, inside the chain horizon; homing steps count
            while (a.step_retries and a.step_end == "check" and tries <= a.step_retries and t < H
                   and not step.check(env)):
                obs, hr = homer(env, obs, step)
                t += int(hr.get("home_steps", 0) or 0)
                b2 = max(min(step_budget(step.task), H - t), 1)
                obs, u2, _ = run_step(env, runner, step, [step], obs, b2, a.oracle_targets, frames, execute=a.execute)
                t += u2
                tries += 1
            name = next(k for k, v in names.items() if v is step)
            ran.append(name)
            rec = {"call": chat.n, "skill": name, "sentence_now": step.sentence, "task": step.task, "seam": seam, "used": used,
                   "budget": budget, "tries": tries, "pointer": ";".join(ladder._STEP_POINTER["log"]),
                   "step_check": bool(step.check(env)), "all_checks": [bool(x.check(env)) for x in steps], "t": t}
            with open(d / "steps.jsonl", "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print("STEP", seed, rec, flush=True)
            if all(x.check(env) for x in steps):
                end = "task_success"
                break
            if t >= H:
                end = "horizon"
                break
            msgs.append(images_msg(obs, f"The skill '{step.sentence}' finished. New images."))
        succ = int(all(x.check(env) for x in steps))
        if frames:
            import imageio.v3 as iio
            iio.imwrite(d / f"video_{'ok' if succ else 'fail'}.mp4", np.stack(frames), fps=10)
        row = dict(chain=a.chain, seed=seed, base=a.base, targets="oracle" if a.oracle_targets else "pointer",
                   step_end=a.step_end, step_retries=a.step_retries,
                   privileged=int(a.step_end == "check" or a.oracle_targets), budget_rule=f"{a.budget_margin}xp{a.budget_pct:g}_{a.seam_budget}",
                   success=succ, steps=t, robot_seconds=round(t / 20, 1), seconds=round(time.time() - t0, 1),
                   llm_calls=chat.n, llm_seconds=round(chat.seconds, 1), prompt_tokens=chat.prompt_tokens,
                   completion_tokens=chat.completion_tokens, n_skill=len(ran), skills=json.dumps(ran),
                   steps_true=json.dumps([bool(x.check(env)) for x in steps]), end_reason=end,
                   agent_claimed_success=int(end == "llm_done"), false_success=int(end == "llm_done" and not succ),
                   instruction=text)
        out.writerow(row)
        print("EPISODE", row, flush=True)


def run_alone(env, runner, steps: list, obs, horizon: int, frames=None, execute: int = 8):
    """The policy acts on its one command until every chain step holds or the horizon ends. Returns obs, steps used,
    and per chain step whether its check was ever true after a chunk step."""
    ever, t = [False] * len(steps), 0
    while t < horizon:
        for x in sim.lerobot_to_env_action(runner.act(obs)[:execute]):
            obs, _, _, _ = env.step(x)
            t += 1
            if frames is not None and t % 4 == 0:
                frames.append(frame(obs))
            now = [bool(x.check(env)) for x in steps]
            ever = [e or n for e, n in zip(ever, now)]
            if all(now) or t >= horizon:
                return obs, t, ever
    return obs, t, ever


def alone_stats_task(chain: str, choice: str) -> str:
    """Our checkpoints unnormalize actions with one task's statistics, and a joint instruction has no task of its own.
    "base" = the chain env's own task. Only tasks whose demos drive have base motion in their statistics, so the
    row records which task was used (docs: say so next to the score)."""
    return ladder.CHAINS[chain][0] if choice == "base" else choice


def cmd_alone(a) -> None:
    """Policy alone (T6b): a sentence checkpoint gets the whole chain instruction once. Same scenes, horizon and
    success check as `episode`; no LLM, no pointer, no scripted seam."""
    import torch
    a.oracle_targets, a.base = True, "oracle"          # no pointer is loaded; the seam is never called
    runner, _, env = _setup_policy(a)
    if runner.format != "sentence":
        raise SystemExit(f"alone needs a sentence checkpoint, not {runner.format}: a point command names one step's target")
    stats = alone_stats_task(a.chain, a.stats_task)
    out = open_out(a, ["chain", "seed", "success", "steps", "horizon", "seconds", "steps_true", "steps_ever", "stats_task",
                       "instruction", "ckpt"])
    for k, (seed, steps, obs) in enumerate(scenes(a, env)):
        t0 = time.time()
        torch.manual_seed(seed)
        runner.episode_seed = seed        # GR00T's noise (policy/groot.py) follows the chain seed; unused by ours
        text = instruction(a.chain, steps)
        H = int(a.horizon_factor * sum(step_budget(x.task) for x in steps))
        todo = steps
        if a.control_first_step:       # positive control: step 1's own sentence, statistics and limit, same code path
            todo, text, stats, H = steps[:1], steps[0].sentence, steps[0].task, paths.horizon(steps[0].task)
        runner.set_task(stats, text)
        frames = [] if k < a.video else None
        obs, t, ever = run_alone(env, runner, todo, obs, H, frames, execute=a.execute)
        true = [bool(x.check(env)) for x in todo]
        if frames:
            import imageio.v3 as iio
            d = Path(a.epdir)
            d.mkdir(parents=True, exist_ok=True)
            iio.imwrite(d / f"alone_{a.chain}_{seed}_{'ok' if all(true) else 'fail'}.mp4", np.stack(frames), fps=10)
        row = dict(chain=a.chain, seed=seed, success=int(all(true)), steps=t, horizon=H, seconds=round(time.time() - t0, 1),
                   steps_true=json.dumps(true), steps_ever=json.dumps(ever), stats_task=stats, instruction=text, ckpt=a.ckpt)
        out.writerow(row)
        print("ALONE", row, flush=True)


def _setup_policy(a):
    from policy.eval import PolicyRunner
    from policy.pointer import Pointer
    if a.starts_file:
        from policy import ladder_home
        ladder_home.set_starts_file(a.starts_file)
    if a.groot:
        # GR00T N1.5 as the executor (Adi, Dec 20, system table): plain sentence per step only, so no pointer targets
        from policy.groot import GrootRunner
        if not a.oracle_targets and a.pointer:   # a --pointer with --oracle-targets serves --base seen only
            raise SystemExit("--groot takes the plain sentence only: run it with --oracle-targets (a --pointer then "
                             "serves --base seen only)")
        a.oracle_targets = True
        runner = GrootRunner(a.groot)
    else:
        runner = PolicyRunner(a.ckpt, device="cpu")
    pointer = Pointer(a.pointer, device="cpu") if a.pointer else None
    if not a.oracle_targets:
        if pointer is None:
            raise SystemExit("pointer targets need --pointer")
        ladder._STEP_POINTER["model"] = pointer
    if a.base == "seen":
        if pointer is None:
            raise SystemExit("--base seen needs --pointer")
        homer = lambda e, o, s: ladder.home_base_seen(e, o, s, pointer, v2=True)      # noqa: E731
    else:
        homer = ladder.HOMERS[SEAM_MODE[a.base]]
    base, _ = ladder.CHAINS[a.chain]
    env = ladder.make_env(base, sorted(set(runner.cams) | {"left", "right", "wrist"}), depth=True)
    return runner, homer, env


def cmd_step(a) -> None:
    """Gate 1 c (and d for a later step): chain step --step-index alone, scripted. Earlier steps' effects are set by
    privileged reset where they have one (door open, water on; ladder alone<k>), then the seam runs (k > 0), then the
    step with its targets. Video."""
    import torch
    runner, homer, env = _setup_policy(a)
    out = open_out(a, ["chain", "seed", "step", "task", "targets", "base", "step_ok", "used", "budget", "seam",
                       "pointer", "seconds"])
    k = a.step_index
    for n, (seed, steps, obs) in enumerate(scenes(a, env)):
        t0 = time.time()
        torch.manual_seed(seed)
        runner.episode_seed = seed        # GR00T's noise (policy/groot.py) follows the chain seed; unused by ours
        for x in steps[:k]:
            if x.pre is not None:
                x.pre(env)
        obs = ladder.refresh(env)
        step = steps[k]
        frames = [] if n < a.video else None
        seam, used0 = None, 0
        ladder._STEP_POINTER["log"] = []
        if k > 0:
            obs, hr = homer(env, obs, step)
            used0 = int(hr.get("home_steps", 0) or 0)
            seam = {kk: hr.get(kk) for kk in ("home_steps", "home_err_cm", "nav_steps", "nav_err_m", "drive_contacts",
                                              "tuck_err_cm", "goal_err_cm") if kk in hr}
        budget = step_budget(step.task) if a.seam_budget == "full" else max(step_budget(step.task) - used0, 1)
        # --trace (R4 tuning): the step runs its whole budget (no stop on its flag, so a missed done is measurable)
        # and its trace is saved; the simulator flag in it is for grading only
        trace = {"eef": [], "grip": [], "flag": [], "img_t": [], "img": []} if a.trace else None
        obs, used, _ = run_step(env, runner, step, [] if a.trace else [step], obs, budget, a.oracle_targets, frames,
                                execute=a.execute, trace=trace)
        ok = int(step.check(env))
        d = Path(a.epdir)
        d.mkdir(parents=True, exist_ok=True)
        if trace is not None:
            np.savez_compressed(d / f"trace_step{k}_{a.chain}_{seed}.npz", eef=np.asarray(trace["eef"], np.float32),
                                grip=np.asarray(trace["grip"], np.float32), flag=np.asarray(trace["flag"], bool),
                                img_t=np.asarray(trace["img_t"], np.int32), img=np.asarray(trace["img"], np.uint8),
                                task=step.task, sentence=step.sentence, budget=budget, execute=a.execute,
                                grasp_cmd=trace.get("grasp_cmd", np.full(3, np.nan)),
                                place_cmd=trace.get("place_cmd", np.full(3, np.nan)),
                                oracle_targets=int(a.oracle_targets))
        if frames:
            import imageio.v3 as iio
            iio.imwrite(d / f"step{k}_{a.chain}_{seed}_{'ok' if ok else 'fail'}.mp4", np.stack(frames), fps=10)
        row = dict(chain=a.chain, seed=seed, step=k, task=step.task, targets="oracle" if a.oracle_targets else "pointer",
                   base=a.base, step_ok=ok, used=used, budget=budget, seam=json.dumps(seam, default=str),
                   pointer=";".join(ladder._STEP_POINTER["log"]), seconds=round(time.time() - t0, 1))
        out.writerow(row)
        print("STEP", row, flush=True)


def start_state(env, obs, step, runner) -> dict:
    """Diagnostic (Adi, Dec 21): the robot and command at the moment a step's policy segment begins. Base xy and yaw
    (world), hand in the base frame, arm joints, gripper opening, the step's fixture and true grasp/place points in
    the base frame. Simulator state, for grading and diagnosis only."""
    from scipy.spatial.transform import Rotation as Rot
    bp, bq = ladder._base_pose(obs)
    rec = {"base_xy": np.round(bp[:2], 3).tolist(),
           "base_yaw_deg": round(float(np.degrees(Rot.from_quat(bq).as_euler("xyz")[2])), 1),
           "eef_base": np.round(ladder._to_base(obs, obs["robot0_eef_pos"]), 3).tolist(),
           "joints": np.round(np.asarray(obs["robot0_joint_pos"], float), 3).tolist(),
           "grip_cm": round(100 * float(abs(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][-1])), 2)}
    fx = step.fixture
    if fx is not None and hasattr(fx, "pos"):
        fb = ladder._to_base(obs, ladder._fx_pos(fx))
        rec["fixture_base"] = np.round(fb, 3).tolist()
        rec["fixture_dist_m"] = round(float(np.linalg.norm(fb[:2])), 3)
    cmd = getattr(runner, "cmd", None)
    if cmd is not None and "has" in cmd:
        for key, k in (("grasp_world", 0), ("place_world", 1)):
            if cmd["has"][k]:
                pb = ladder._to_base(obs, np.asarray(cmd[key], float))
                rec[key.split("_")[0] + "_true_base"] = np.round(pb, 3).tolist()
                rec[key.split("_")[0] + "_true_dist_m"] = round(float(np.linalg.norm(pb[:2])), 3)
    return rec


def cmd_diag(a) -> None:
    """Diagnostic (Adi, Dec 21): why do later chain steps fail? Step --step-index k of each scene from two starts:
    --diag-mode clean: earlier steps' effects set by privileged reset (as `step`), then the seam, then step k;
    --diag-mode chain: the policy runs steps 0..k-1 in the chain's order (each ended by its simulator flag or its
    budget, with the seam between steps), then the seam, then step k. Same scenes, policy, pointer and seam. One row
    per scene: the start state of step k (start_state), its pointer error, and whether it succeeded."""
    import torch
    runner, homer, env = _setup_policy(a)
    out = open_out(a, ["chain", "seed", "mode", "step", "task", "prev_ok", "step_ok", "used", "budget", "pointer",
                       "start", "seam", "seconds"])
    k = a.step_index
    d = Path(a.epdir)
    d.mkdir(parents=True, exist_ok=True)
    nvid = 0
    for seed, steps, obs in scenes(a, env):
        t0 = time.time()
        torch.manual_seed(seed)
        runner.episode_seed = seed
        prev_ok = []
        if a.diag_mode == "clean":
            for x in steps[:k]:
                if x.pre is not None:
                    x.pre(env)
            obs = ladder.refresh(env)
        else:
            for j, x in enumerate(steps[:k]):
                used0 = 0
                if j > 0:
                    obs, hr = homer(env, obs, x)
                    used0 = int(hr.get("home_steps", 0) or 0)
                ladder._STEP_POINTER["log"] = []
                obs, _, _ = run_step(env, runner, x, [x], obs, step_budget(x.task), a.oracle_targets, None,
                                     execute=a.execute)
                prev_ok.append(int(x.check(env)))
        step = steps[k]
        seam, used0 = None, 0
        if k > 0:
            obs, hr = homer(env, obs, step)
            used0 = int(hr.get("home_steps", 0) or 0)
            seam = {kk: hr.get(kk) for kk in SEAM_KEYS
                    if kk in hr}
        ladder.set_step(runner, env, step)
        st = start_state(env, obs, step, runner)
        start_img = frame(obs)
        if a.seam_only:
            # chain fix 2/3 probe: the seam alone (drive path, homing), no policy step
            import imageio.v3 as iio
            iio.imwrite(d / f"seam_{a.diag_mode}_k{k}_{a.chain}_{seed}.png", start_img)
            row = dict(chain=a.chain, seed=seed, mode=a.diag_mode, step=k, task=step.task, prev_ok=json.dumps(prev_ok),
                       step_ok="", used=0, budget=0, pointer="", start=json.dumps(st),
                       seam=json.dumps(seam, default=str), seconds=round(time.time() - t0, 1))
            out.writerow(row)
            print("DIAG", row, flush=True)
            continue
        ladder._STEP_POINTER["log"] = []
        frames = [] if nvid < a.video else None
        # full step budget whatever the seam used (the chain rows subtract seam steps, which left some drawer steps
        # 1 step); seam steps are logged in `seam`
        budget = step_budget(step.task)
        obs, used, _ = run_step(env, runner, step, [step], obs, budget, a.oracle_targets, frames, execute=a.execute)
        ok = int(step.check(env))
        import imageio.v3 as iio
        tag = f"{a.diag_mode}_k{k}_{a.chain}_{seed}_{'ok' if ok else 'fail'}"
        iio.imwrite(d / f"start_{tag}.png", start_img)
        if frames is not None and not ok:
            iio.imwrite(d / f"{tag}.mp4", np.stack(frames), fps=10)
            nvid += 1
        row = dict(chain=a.chain, seed=seed, mode=a.diag_mode, step=k, task=step.task, prev_ok=json.dumps(prev_ok),
                   step_ok=ok, used=used, budget=budget, pointer=";".join(ladder._STEP_POINTER["log"]),
                   start=json.dumps(st), seam=json.dumps(seam, default=str), seconds=round(time.time() - t0, 1))
        out.writerow(row)
        print("DIAG", row, flush=True)


def cmd_check(a) -> None:
    """Gate 1 e: each chain step's check is False in the chain's start state and after the robot does nothing for the
    whole chain horizon, and True once the step's effect is set by privileged reset (door, drawer, faucet). The
    pick-place checks are the atomic tasks' own, already passed by the demo replay test (tests before trust)."""
    base, _ = ladder.CHAINS[a.chain]
    env = ladder.make_env(base, ["left", "right", "wrist"])
    out = open_out(a, ["chain", "seed", "case", "checks", "expected", "correct"])
    for seed, steps, obs in scenes(a, env):
        st0 = [bool(x.check(env)) for x in steps]
        H = int(a.horizon_factor * sum(step_budget(x.task) for x in steps))
        zero = np.zeros(env.action_dim)
        for _ in range(H):
            env.step(zero)
        st1 = [bool(x.check(env)) for x in steps]
        for case, st in (("start", st0), ("noop", st1)):
            out.writerow(dict(chain=a.chain, seed=seed, case=case, checks=json.dumps(st), expected="all false",
                              correct=int(not any(st))))
            print("CHECK", a.chain, seed, case, st, flush=True)
        for x in steps:
            if x.task == "OpenDrawer":           # no stock setter in ladder: open every drawer joint
                x.fixture.set_door_state(min=1.0, max=1.0, env=env)
            elif x.pre is not None:
                x.pre(env)
        ladder.refresh(env)
        st2 = [bool(x.check(env)) if (x.pre is not None or x.task == "OpenDrawer") else None for x in steps]
        out.writerow(dict(chain=a.chain, seed=seed, case="set", checks=json.dumps(st2), expected="set steps true",
                          correct=int(all(v for v in st2 if v is not None))))
        print("CHECK", a.chain, seed, "set", st2, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "episode", "step", "check", "alone", "diag"))
    ap.add_argument("--step-index", type=int, default=0)
    ap.add_argument("--seam-only", action="store_true", help="diag: run only the seam before step k (drive, homing)")
    ap.add_argument("--seeds", default="", help="comma list of scene seeds (overrides --seed0/--episodes)")
    ap.add_argument("--seam-fix", action="store_true",
                    help="chain fixes 2+3 (Dec 21): end a blocked base drive and back off 5 cm; homing cap 300 and "
                         "one lifted retry on a miss > 2 cm (sets RUA_SEAM_FIX=1)")
    ap.add_argument("--seam-budget", default="full", choices=["full", "subtract"],
                    help="episode: full = each step its full budget (seam steps count to the horizon only); "
                         "subtract = budget minus the seam's steps (rows before Dec 21)")
    ap.add_argument("--diag-mode", default="clean", choices=["clean", "chain"],
                    help="diag: step k from a privileged clean start, or after the policy ran steps 0..k-1")
    ap.add_argument("--chain", required=True, choices=sorted(ladder.CHAINS))
    ap.add_argument("--base", default="oracle", choices=sorted(SEAM_MODE))
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=2000)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--groot", default="", help="host:port of a policy/groot.py server: GR00T N1.5 executes, not --ckpt")
    ap.add_argument("--execute", type=int, default=8, help="actions run per chunk (ours 8; GR00T 16 as in T8b/T8c)")
    ap.add_argument("--pointer", default="")
    ap.add_argument("--oracle-targets", action="store_true")
    ap.add_argument("--starts-file", default="policy/ladder_starts_v2.json")
    ap.add_argument("--video", type=int, default=0)
    ap.add_argument("--max-calls", type=int, default=8)
    ap.add_argument("--step-end", default="budget", choices=["budget", "check"],
                    help="budget: a step ends on its budget or when every chain step holds (no simulator signal); "
                         "check: also when the step's own check holds (oracle done signal, reference row)")
    ap.add_argument("--budget-pct", type=float, default=90.0)
    ap.add_argument("--budget-margin", type=float, default=1.2)
    ap.add_argument("--horizon-factor", type=float, default=2.0,
                    help="robot-step cap per chain: this x the sum of the chain's step budgets (seams count)")
    ap.add_argument("--url", default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--model", default="Qwen3.8-Flash-Next")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--retries", type=int, default=50)
    ap.add_argument("--retry-budget", type=float, default=600.0)
    ap.add_argument("--epdir", default="runs/full_system_robocasa")
    ap.add_argument("--trace", action="store_true",
                    help="step: R4 tuning trace (hand, gripper, step flag per env step; an image per chunk); the step "
                         "runs its whole budget")
    ap.add_argument("--out", required=True)
    ap.add_argument("--control-first-step", action="store_true", help="alone: give only step 1's own sentence (positive control)")
    ap.add_argument("--stats-task", default="base", help="alone: whose action statistics to use (default: the chain env's own task)")
    ap.add_argument("--step-retries", type=int, default=0,
                    help="with --step-end check: retry a step the simulator says failed, up to N more times (privileged)")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.seam_fix:
        os.environ["RUA_SEAM_FIX"] = "1"
    global STEP_MARGIN, BUDGET_PCT
    STEP_MARGIN, BUDGET_PCT = a.budget_margin, a.budget_pct
    {"plan": cmd_plan, "episode": cmd_episode, "step": cmd_step, "check": cmd_check, "alone": cmd_alone, "diag": cmd_diag}[a.cmd](a)


if __name__ == "__main__":
    main()
