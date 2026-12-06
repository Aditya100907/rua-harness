"""Agent-side robustness for multi-step tasks: plan, verify, retry, recover, no early "done".

    python -m policy.commander.robust_agent --ckpt CKPT --tasks StackBowlsCabinet --episodes 20 \
        --url "$OPENAI_BASE_URL" --model Qwen3.8-Flash-Next --api-key-env OPENAI_API_KEY --no-schema \
        --reasoning-effort high --canon --plan --verify --retries 2 --recover --final-check --note full

Same scenes, skill library, policy and grading as policy/commander/composite_agent.py (composite tasks: demo
starting states; the 3 smoke atomic tasks: seeds 1000+i, as open_model.py). Each option switches separately:
  --canon        the agent's sentence goes onto the chosen skill's training wording (phrasebook.py).
  --plan         (a) one call first: a numbered plan of skill steps, each with a sentence and what the cameras
                 show when it worked. The harness then runs the steps in order (no call per step).
  --verify       (b) after each step the agent gets new images and answers {"done": "yes" | "no"} for that step.
                 Without --retries a "no" is only logged and the next step runs (measures the judge).
  --retries N    (c) on "no", run the same step again with the agent's corrected sentence (and skill), up to
                 N more times.
  --recover      (d) after two failed tries of a step, the agent must pick a different skill or a clearly
                 different sentence (a repeat of an earlier try is refused once).
  --final-check  (e) after the last step, the agent checks the whole job; if it says not done it writes the
                 missing steps, which run with the same settings (at most --final-rounds rounds). With --plan
                 the agent cannot end the episode before every step has run.
Without --plan the loop is composite_agent.py's (the agent picks one skill per reply or says done); --done-check
then makes the harness ask once to check every part of the job before a "done" is accepted.

Grading only (never shown to the model): env success at every step (a skill stops on it) and the progress
checks (policy.composite.progress) after each skill; for atomic tasks progress is "success=0/1".
One CSV row per episode, results/README.md columns plus progress and agent counters; calls in EPDIR/calls.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np

from policy import paths, sim
from policy.commander.composite_agent import CAMS, SKILLS, image_content, parse_json
from policy.commander.open_model import Chat, LLMUnavailable, is_invalid_llm, server_url, strip_old_images
from policy.commander.phrasebook import canonical_sentence

ATOMIC = set(SKILLS)


# ---------------------------------------------------------------------------------------------------- episodes
class AtomicEpisode:
    """A single-step task scene (seed-based reset, as policy/eval.py and open_model.py), with the composite
    episode's interface. Progress is the success flag."""

    def __init__(self, task: str, seed: int, ckpt: str, epdir: Path, device: str = ""):
        from policy.run_skill import _runner, default_device
        self.task, self.ep, self.ckpt, self.dir = task, seed, ckpt, epdir
        self.device = device or default_device()
        _runner(ckpt, self.device)                  # policy before env (render corruption on the Mac)
        cfg = Path(ckpt).parent / "config.json"
        ck_cams = json.loads(cfg.read_text()).get("cams", ["left", "right"]) if cfg.exists() else ["left", "right"]
        self.env = sim.make_env(paths.task_dir(task), cams=list(dict.fromkeys(list(ck_cams) + list(CAMS))))
        self.env.rng = np.random.default_rng(seed)
        self.obs = self.env.reset()
        self.lang = self.env.get_ep_meta().get("lang", "")
        self.horizon = paths.horizon(task)
        self.steps, self.success, self.log = 0, False, []
        epdir.mkdir(parents=True, exist_ok=True)

    def images(self) -> dict:
        return {c: sim.images(self.obs, [c])[0] for c in CAMS}

    def run_skill(self, skill: str, sentence: str, max_seconds: float, extra: dict | None = None) -> dict:
        from policy.run_skill import run_skill
        left = self.horizon - self.steps
        r = run_skill(self.env, sentence, max_seconds=min(max_seconds, left / 20), checkpoint=self.ckpt,
                      task=skill, obs=self.obs, device=self.device)
        self.obs, self.steps = r["obs"], self.steps + r["steps"]
        self.success = self.success or r["grading_only"]["success"]
        self.log.append({"skill": skill, "sentence": sentence, "max_seconds": max_seconds, "steps": r["steps"],
                         "reason": r["reason"], "progress": f"success={int(self.success)}",
                         "success_so_far": self.success, **(extra or {})})
        return {"robot_seconds": r["steps"] / 20, "robot_seconds_left": (self.horizon - self.steps) / 20}


def make_episode(task: str, i: int, ckpt: str, epdir: Path, device: str, seed0: int):
    if task in ATOMIC:
        return AtomicEpisode(task, seed0 + i, ckpt, epdir, device)
    from policy.commander.composite_agent import CompositeEpisode
    ep = CompositeEpisode(task, i, ckpt, epdir, device=device)
    _orig = ep.run_skill

    def run_skill(skill, sentence, max_seconds, extra=None):     # same as AtomicEpisode: extra fields in the log
        r = _orig(skill, sentence, max_seconds)
        ep.log[-1].update(extra or {})
        return r
    ep.run_skill = run_skill
    return ep


def scene_categories(ep) -> list | None:
    try:
        from policy.label_commands import ep_names
        return [c for c in ep_names(ep.env.get_ep_meta())["objects"].values() if c] or None
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------------ prompts
HEAD = """You command a one-armed mobile robot in a simulated kitchen. You plan; a fast learned policy moves \
the robot. The policy knows a fixed set of short skills, each started with one plain English sentence.

Skills (name: what it does):
{skills}

You see three cameras: "left" and "right" are fixed on the robot's base and look forward; "wrist" is on the gripper.
A pick-and-place skill does the whole pick and place in one step. A skill does not stop by itself when its step is \
done: it runs for its max_seconds (5 to {max_s}). Name objects and places as the job does. Reply with one JSON \
object and nothing else."""

STEP_FIELDS = ('"skill": "<skill name>", "sentence": "<what the robot should do, one short sentence, e.g. pick the '
               'cup from the counter and place it in the sink>"{names}, "max_seconds": <5 to {max_s}>')
NAME_FIELDS = (', "object": "<the thing to pick or act on>", "from": "<where it is now, pick skills>", '
               '"to": "<where it goes, pick skills>"')

BASE_SYSTEM = HEAD + """
Each turn reply either
  {{"thought": "<one or two short sentences>", "action": "run_skill", {step}}}
or, when the job is finished:
  {{"thought": "...", "action": "done"}}
After each skill you get new images: check whether the step worked and repeat or correct it if not. You have \
{turns} replies and {robot_s:.0f} robot seconds in total."""

PLAN_ASK = """Job: {lang}
Robot time: {robot_s:.0f} seconds in total for all steps. Current images follow.
First write the plan: the skill steps that do the whole job, in order, as few as needed. Reply with
  {{"thought": "<short>", "plan": [{{"step": 1, {step}, "done_when": "<what the cameras show when this step \
worked>"}}, ...]}}"""

VERIFY_ASK = """Step {i} of {n} ran (try {k}): skill {skill}, sentence "{sentence}". It stopped after {sec:.1f} robot \
seconds; robot time left {left:.1f} s. This step is done when: {done_when}
Look carefully at the new images: is this step done?{extra}"""
VERIFY_ONLY = ' Reply {"thought": "<what you see>", "done": "yes" | "no"}.'
VERIFY_RETRY = (' Reply {{"thought": "<what you see>", "done": "yes" | "no"}}; if "no", also give the next try of '
                'this same step: {step} (the same or a corrected sentence; the same or another skill).')
RECOVER = (' This step has failed {k} times with: {tries}. Do not repeat these: choose a different skill from the '
           'list, or a clearly different sentence.')

FINAL_ASK = """All plan steps have run. Robot time left {left:.1f} s. Look at every part of the job in the new \
images: "{lang}". Is the whole job done? Reply {{"thought": "<what you see>", "done": "yes" | "no", "plan": \
[<only if "no": the missing steps, same form as before>]}}"""

DONE_CHECK = ("Before finishing, look at every part of the job in the images again: \"{lang}\". If any part is not "
              "visibly done, send run_skill for it; if all of it is done, reply done again.")


def yes(v) -> bool | None:
    if isinstance(v, bool):
        return v
    s = str(v or "").strip().lower()
    return True if s in ("yes", "y", "true", "done") else False if s in ("no", "n", "false", "not done") else None


# ---------------------------------------------------------------------------------------------------- the agent
class Agent:
    """One episode's agent loop. `ep` is an episode (images(), run_skill(), success, steps, horizon, log, lang);
    `chat` is open_model.Chat (or any callable messages -> text with .n, .prompt_tokens, .completion_tokens)."""

    def __init__(self, ep, chat, *, img_size=512, max_calls=30, max_skill_s=40.0, wall_limit=3600.0, keep_images=2,
                 canon=False, plan=False, verify=False, retries=0, recover=False, final_check=False,
                 final_rounds=2, done_check=False, categories=None, image_fn=None):
        self.ep, self.chat = ep, chat
        self.img_size, self.max_calls, self.max_skill_s = img_size, max_calls, max_skill_s
        self.wall_limit, self.keep_images = wall_limit, keep_images
        self.canon, self.plan_on, self.verify, self.retries = canon, plan, verify, retries
        self.recover, self.final_check, self.final_rounds, self.done_check = recover, final_check, final_rounds, done_check
        self.categories = categories
        self.image_fn = image_fn or (lambda: image_content(self.ep.images(), self.img_size))
        self.t0 = time.time()
        self.status = ""
        self.c = dict(n_plan_steps=0, n_verify=0, n_yes=0, n_no=0, n_unparsed=0, n_retry=0, n_recover=0,
                      n_final=0, n_final_no=0, n_refused=0, n_done_check=0, n_steps_unverified=0)
        self.plans: list = []
        self.judgments: list = []

    # -- helpers
    def skills_text(self):
        return "\n".join(f"  {k}: {v}" for k, v in SKILLS.items())

    def step_fields(self):
        return STEP_FIELDS.format(names=NAME_FIELDS if self.canon else "", max_s=int(self.max_skill_s))

    def stop_reason(self) -> str | None:
        if self.ep.success:
            return "task_success"
        if self.ep.steps >= self.ep.horizon:
            return "out_of_time"
        if self.chat.n >= self.max_calls:
            return "max_calls"
        if time.time() - self.t0 - getattr(self.chat, "wait_seconds", 0.0) > self.wall_limit:   # slot waits, backoff excluded
            return "wall_limit"
        return None

    def ask(self, messages) -> dict | None:
        """One model call; the parsed JSON object or None. Raises on endpoint errors."""
        text = self.chat(messages)
        messages.append({"role": "assistant", "content": text})
        r = parse_json(text)
        return r if isinstance(r, dict) else None

    def sentence_for(self, step: dict) -> str:
        s = str(step.get("sentence") or "").strip()
        if not self.canon:
            return s
        return canonical_sentence(step["skill"], s, step.get("object"), step.get("from"), step.get("to"),
                                  self.categories)

    def seconds(self, step: dict) -> float:
        try:
            sec = float(step.get("max_seconds") or 20)
        except (TypeError, ValueError):
            sec = 20.0
        return max(1.0, min(sec, self.max_skill_s))

    def run(self, step: dict, **extra) -> dict:
        sent = self.sentence_for(step)
        r = self.ep.run_skill(step["skill"], sent, self.seconds(step),
                              extra={"agent_sentence": step.get("sentence", ""), **extra})
        return {**r, "sent": sent}

    @staticmethod
    def valid(step) -> bool:
        return isinstance(step, dict) and step.get("skill") in SKILLS and bool(str(step.get("sentence") or "").strip())

    def image_msg(self, text: str) -> dict:
        return {"role": "user", "content": [{"type": "text", "text": text}] + self.image_fn()}

    # -- base loop (composite_agent.py's, plus --canon and --done-check)
    def run_base(self):
        sysmsg = BASE_SYSTEM.format(skills=self.skills_text(), max_s=int(self.max_skill_s),
                                    step=self.step_fields(), turns=self.max_calls, robot_s=self.ep.horizon / 20)
        messages = [{"role": "system", "content": sysmsg},
                    self.image_msg(f"Job: {self.ep.lang}\nCurrent images:")]
        checked = False
        while True:
            stop = self.stop_reason()
            if stop:
                return stop
            reply = self.ask(messages)
            if reply is None:
                self.c["n_unparsed"] += 1
                messages.append({"role": "user", "content": "That was not one JSON object. Reply with one JSON object."})
                continue
            if reply.get("action") == "done":
                if self.done_check and not checked:
                    checked = True
                    self.c["n_done_check"] += 1
                    messages.append(self.image_msg(DONE_CHECK.format(lang=self.ep.lang) + " Current images:"))
                    continue
                return "done"
            if not self.valid(reply):
                self.c["n_refused"] += 1
                messages.append({"role": "user", "content": "Command refused: run_skill needs a skill from the list "
                                 "and a sentence. Send a corrected reply."})
                continue
            r = self.run(reply)
            stop = self.stop_reason()
            if stop in ("task_success", "out_of_time"):
                return stop
            strip_old_images(messages, self.keep_images - 1 if self.keep_images > 0 else 0)
            messages.append(self.image_msg(
                f"The skill stopped after {r['robot_seconds']:.1f} robot seconds. Robot time left: "
                f"{r['robot_seconds_left']:.1f} seconds. Replies left: {self.max_calls - self.chat.n}. New images:"))

    # -- plan loop
    def get_plan(self, messages, first: bool) -> list:
        for _ in range(3):
            reply = self.ask(messages)
            plan = reply.get("plan") if isinstance(reply, dict) else None
            if isinstance(plan, list):
                steps = [s for s in plan if self.valid(s)]
                if steps or not first:
                    if len(steps) < len(plan):
                        self.c["n_refused"] += len(plan) - len(steps)
                    return steps
            self.c["n_unparsed" if reply is None else "n_refused"] += 1
            if self.stop_reason():
                return []
            messages.append({"role": "user", "content": 'Reply with one JSON object {"thought": ..., "plan": [...]} '
                             "where every step has a skill from the list and a sentence."})
        return []

    def run_plan(self):
        sysmsg = HEAD.format(skills=self.skills_text(), max_s=int(self.max_skill_s))
        messages = [{"role": "system", "content": sysmsg},
                    self.image_msg(PLAN_ASK.format(lang=self.ep.lang, robot_s=self.ep.horizon / 20,
                                                   step=self.step_fields()))]
        steps = self.get_plan(messages, first=True)
        self.plans.append(steps)
        self.c["n_plan_steps"] += len(steps)
        if not steps:
            return self.stop_reason() or "no_plan"
        rounds = 0
        while True:
            stop = self.run_steps(steps, messages)
            if stop:
                return stop
            if not self.final_check or rounds >= self.final_rounds:
                return "plan_complete"
            stop = self.stop_reason()
            if stop:
                return stop
            rounds += 1
            self.c["n_final"] += 1
            strip_old_images(messages, self.keep_images - 1 if self.keep_images > 0 else 0)
            messages.append(self.image_msg(FINAL_ASK.format(left=(self.ep.horizon - self.ep.steps) / 20,
                                                            lang=self.ep.lang)))
            reply = self.ask(messages)
            d = yes(reply.get("done")) if isinstance(reply, dict) else None
            self.judgments.append({"kind": "final", "done": d, "after_skill": len(self.ep.log)})
            if d is not False:
                return "plan_complete_checked" if d else "final_unparsed"
            self.c["n_final_no"] += 1
            steps = [s for s in (reply.get("plan") or []) if self.valid(s)] if isinstance(reply.get("plan"), list) else []
            self.plans.append(steps)
            if not steps:
                return "final_no_steps"

    def run_steps(self, steps: list, messages: list) -> str | None:
        n = len(steps)
        for i, step in enumerate(steps, 1):
            cur, tries = dict(step), []
            for k in range(1, 2 + max(0, self.retries)):
                stop = self.stop_reason()
                if stop in ("task_success", "out_of_time", "wall_limit"):
                    return stop
                if stop == "max_calls" and self.verify:
                    return stop
                r = self.run(cur, plan_step=i, attempt=k)
                tries.append((cur["skill"], r["sent"]))
                if k > 1:
                    self.c["n_retry"] += 1
                stop = self.stop_reason()
                if stop in ("task_success", "out_of_time"):
                    return stop
                if not self.verify:
                    self.c["n_steps_unverified"] += 1
                    break
                if stop:
                    return stop
                last = k == 1 + max(0, self.retries)
                extra = VERIFY_ONLY if (self.retries <= 0 or last) else \
                    VERIFY_RETRY.format(step=self.step_fields())
                if self.recover and not last and self.retries > 0 and k >= 2:
                    extra += RECOVER.format(k=k, tries="; ".join(f'{s}: "{t}"' for s, t in tries))
                strip_old_images(messages, self.keep_images - 1 if self.keep_images > 0 else 0)
                messages.append(self.image_msg(VERIFY_ASK.format(
                    i=i, n=n, k=k, skill=cur["skill"], sentence=r["sent"], sec=r["robot_seconds"],
                    left=r["robot_seconds_left"], done_when=step.get("done_when") or "(not given)", extra=extra)
                    + " New images:"))
                self.c["n_verify"] += 1
                reply = self.ask(messages)
                d = yes(reply.get("done")) if isinstance(reply, dict) else None
                self.judgments.append({"kind": "step", "plan_step": i, "attempt": k, "done": d,
                                       "after_skill": len(self.ep.log), "progress": self.ep.log[-1]["progress"]})
                self.ep.log[-1]["judged_done"] = d
                if d is None:
                    self.c["n_unparsed"] += 1
                if d is not False:              # yes, or unparsed: move on
                    if d:
                        self.c["n_yes"] += 1
                    break
                self.c["n_no"] += 1
                if last or self.retries <= 0:
                    break
                nxt = {kk: reply.get(kk) for kk in ("skill", "sentence", "object", "from", "to", "max_seconds")
                       if reply.get(kk) not in (None, "")}
                cand = {**cur, **nxt}
                if not self.valid(cand):
                    cand = cur
                if self.recover and k >= 2:
                    self.c["n_recover"] += 1
                    if (cand["skill"], self.sentence_for(cand)) in tries:
                        # refused once: ask for a different skill or sentence
                        messages.append({"role": "user", "content": "That repeats an earlier try. " + RECOVER.format(
                            k=k, tries="; ".join(f'{s}: "{t}"' for s, t in tries)) +
                            ' Reply {"thought": ..., ' + self.step_fields() + "}."})
                        if self.stop_reason():
                            return self.stop_reason()
                        rr = self.ask(messages)
                        c2 = {**cur, **{kk: rr.get(kk) for kk in ("skill", "sentence", "object", "from", "to",
                                                                  "max_seconds") if rr.get(kk) not in (None, "")}} \
                            if isinstance(rr, dict) else cur
                        cand = c2 if self.valid(c2) else cand
                cur = cand
        return None

    def go(self) -> str:
        try:
            self.status = self.run_plan() if self.plan_on else self.run_base()
        except LLMUnavailable as e:      # rate limit or outage outlasted the retries: not a result, rerun it
            self.status = f"invalid_llm: {e}"[:200]
        except Exception as e:           # any other endpoint error: the episode ends, recorded as such
            self.status = f"llm_error: {type(e).__name__}: {e}"[:200]
        return self.status


# ------------------------------------------------------------------------------------------------------- runner
def run_episode(task, i, ckpt, epdir: Path, chat_args: dict, opts: dict, device: str, seed0: int) -> dict:
    from policy.composite import stages_done
    epdir.mkdir(parents=True, exist_ok=True)
    (epdir / "calls.jsonl").unlink(missing_ok=True)
    chat = Chat(log_path=epdir / "calls.jsonl", **chat_args)
    ep = make_episode(task, i, ckpt, epdir, device, seed0)
    agent = Agent(ep, chat, categories=scene_categories(ep) if opts.get("canon") else None, **opts)
    status = agent.go()
    final = ep.log[-1]["progress"] if ep.log else ""
    done, n = stages_done(final) if final else (0, 0)
    (epdir / "final.json").write_text(json.dumps({"task": task, "episode": i, "lang": ep.lang,
                                                  "success": int(ep.success), "status": status, "log": ep.log,
                                                  "plans": agent.plans, "judgments": agent.judgments,
                                                  "counters": agent.c}, indent=1, default=str))
    ep.env.close()
    return {"success": int(ep.success), "seconds": round(time.time() - agent.t0, 1), "llm_calls": chat.n,
            "input_tokens": chat.prompt_tokens, "output_tokens": chat.completion_tokens, "cost_usd": 0,
            "llm_seconds": round(chat.seconds, 1), "llm_retries": getattr(chat, "n_retry", 0),
            "llm_wait_seconds": round(getattr(chat, "wait_seconds", 0.0), 1), "robot_seconds": ep.steps / 20, "n_skill": len(ep.log),
            "progress": final, "stages_done": done, "n_stages": n, "agent_status": status, "instruction": ep.lang,
            "skills": " | ".join(l["skill"] for l in ep.log), "sentences": " | ".join(l["sentence"] for l in ep.log),
            "agent_sentences": " | ".join(str(l.get("agent_sentence", "")) for l in ep.log),
            "plan": json.dumps(agent.plans[0] if agent.plans else []), "judgments": json.dumps(agent.judgments),
            "chain": json.dumps(ep.log, default=str), **agent.c}


COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "condition", "canon", "plan_on", "verify", "retries",
        "recover", "final_check", "done_check", "robot_seconds", "n_skill", "progress", "stages_done", "n_stages",
        "llm_seconds", "agent_status", "n_plan_steps", "n_verify", "n_yes", "n_no", "n_unparsed", "n_retry",
        "n_recover", "n_final", "n_final_no", "n_refused", "n_done_check", "n_steps_unverified", "model",
        "img_size", "max_calls", "max_skill_seconds", "horizon", "instruction", "skills", "sentences",
        "agent_sentences", "plan", "judgments", "chain", "llm_retries", "llm_wait_seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", nargs="+", required=True, help="composite tasks and/or atomic tasks")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--start", type=int, default=0, help="first scene: composite demo index / atomic seed offset")
    ap.add_argument("--seed0", type=int, default=1000, help="atomic task i uses seed seed0 + i (as open_model.py)")
    ap.add_argument("--note", default="robust")
    ap.add_argument("--condition", default="", help="label for the CSV (default: from the flags)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epdir", default=None)
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default="vlm")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--no-schema", action="store_true", help="accepted for symmetry; replies are always parsed "
                    "from text here (the phases need different JSON shapes)")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--max-calls", type=int, default=30)
    ap.add_argument("--max-skill-seconds", type=float, default=40)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--keep-images", type=int, default=2)
    ap.add_argument("--wall-limit", type=float, default=3600)
    ap.add_argument("--http-retries", type=int, default=50, help="max HTTP retries (429/5xx/timeout, backoff "
                    "with jitter); then the episode is invalid_llm")
    ap.add_argument("--retry-budget", type=float, default=600.0, help="seconds of backoff before invalid_llm")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--canon", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--recover", action="store_true")
    ap.add_argument("--final-check", action="store_true")
    ap.add_argument("--final-rounds", type=int, default=2)
    ap.add_argument("--done-check", action="store_true")
    args = ap.parse_args()
    ck = Path(args.ckpt)
    fmt = json.loads((ck.parent / "config.json").read_text()).get("format", "sentence")
    if fmt != "sentence":
        raise SystemExit(f"this agent sends sentences; checkpoint format is {fmt!r}")
    cond = args.condition or "+".join([x for x, on in (("canon", args.canon), ("plan", args.plan),
                                                         ("verify", args.verify), (f"retry{args.retries}", args.retries > 0),
                                                         ("recover", args.recover), ("final", args.final_check),
                                                         ("donecheck", args.done_check)) if on]) or "base"
    out = Path(args.out) if args.out else paths.REPO / "results" / f"{dt.date.today()}_agent_plus_policy_robust_{args.note}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(args.epdir) if args.epdir else paths.REPO.parent / "runs" / "robust_agent" / args.note
    extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
    chat_args = dict(url=server_url(args.url), model=args.model, max_tokens=args.max_tokens, timeout=600,
                     api_key=os.environ.get(args.api_key_env, "") if args.api_key_env else "",
                     json_schema=None, extra=extra, retries=args.http_retries,
                     retry_budget_s=args.retry_budget)
    opts = dict(img_size=args.img_size, max_calls=args.max_calls, max_skill_s=args.max_skill_seconds,
                wall_limit=args.wall_limit, keep_images=args.keep_images, canon=args.canon, plan=args.plan,
                verify=args.verify, retries=args.retries, recover=args.recover, final_check=args.final_check,
                final_rounds=args.final_rounds, done_check=args.done_check)
    done_keys = set()
    if out.exists() and out.stat().st_size:   # resume: skip finished episodes, rerun invalid_llm / llm_error ones
        first = open(out).readline()
        if first.startswith("task,"):
            old = list(csv.DictReader(open(out)))
        else:   # a shard whose header was lost (base condition, Nov 29): rows are COLS order, maybe without new columns
            raw = [r for r in csv.reader(open(out)) if r]
            n = {len(r) for r in raw}
            if not n <= {len(COLS), len(COLS) - 2}:
                raise SystemExit(f"{out}: no header and rows of {n} fields; expected {len(COLS)} or {len(COLS) - 2}")
            old = [dict(zip(COLS, r)) for r in raw]
            old = [{k: r.get(k, "") for k in COLS} for r in old]
        done_keys = {(r["task"], int(r["episode"])) for r in old if not is_invalid_llm(r.get("agent_status", ""))}
        if not first.startswith("task,") or list(old[0].keys() if old else []) != COLS:   # a shard from before new columns: same rows, new header
            with open(out, "w", newline="") as g:
                ww = csv.DictWriter(g, fieldnames=COLS, extrasaction="ignore")
                ww.writeheader()
                ww.writerows(old)
    new = not out.exists() or out.stat().st_size == 0
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if new:
        w.writeheader()
    from policy.composite import composite_horizon
    commit = paths.code_commit()
    for task in args.tasks:
        for i in range(args.start, args.start + args.episodes):
            if (task, i) in done_keys:
                continue
            r = run_episode(task, i, str(ck), root / f"{task}_{i}", chat_args, opts, args.device, args.seed0)
            row = dict(task=task, episode=i, seed=args.seed0 + i if task in ATOMIC else -1, code_commit=commit,
                       format=fmt, checkpoint_step=ck.stem.split("_")[-1], run_id=ck.parent.name, condition=cond,
                       canon=int(args.canon), plan_on=int(args.plan), verify=int(args.verify), retries=args.retries,
                       recover=int(args.recover), final_check=int(args.final_check), done_check=int(args.done_check),
                       model=args.model, img_size=args.img_size, max_calls=args.max_calls,
                       max_skill_seconds=args.max_skill_seconds,
                       horizon=paths.horizon(task) if task in ATOMIC else composite_horizon(task), **r)
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row[k] for k in ("task", "episode", "condition", "success", "progress", "seconds",
                                                   "llm_calls", "input_tokens", "n_skill", "agent_status",
                                                   "n_yes", "n_no", "n_retry", "sentences")}), flush=True)
    f.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
