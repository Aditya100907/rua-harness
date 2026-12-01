"""Agent plus policy on RoboCasa composite tasks: an LLM plans the steps, our policy runs each one.

    python -m policy.commander.composite_agent --ckpt CKPT --tasks StackBowlsCabinet --episodes 20 \
        --url "$OPENAI_BASE_URL" --model Qwen3.8-Flash-Next --api-key-env OPENAI_API_KEY --note flash

The scene is a composite demo's starting state (the same demo scenes as policy alone, policy/composite.py).
The agent sees the task instruction and the left, right and wrist camera images. It picks the subtask
sequence itself: each turn it replies with one JSON object, either
    {"thought": ..., "action": "run_skill", "skill": <one of the 18 trained skills>, "sentence": ...,
     "max_seconds": ...}
or {"thought": ..., "action": "done"}. The sentence goes to the policy (sentence checkpoints); the skill name
picks the policy's normalization statistics (the policy was trained per atomic task). It never sees the
demo's subtask labels, the success check or the progress checks. After each skill it gets new images.
Limits: --max-calls model replies, the composite's RoboCasa horizon of robot time, --wall-limit seconds.

Grading only (never shown to the model): env._check_success() at every step (the skill also stops on it),
and policy.composite.progress() after each skill. One CSV row per episode (results/README.md columns plus
progress, stages_done, robot_seconds, n_skill, sentences); per-call log in EPDIR/calls.jsonl.

Full-system options (Nov 29, STANDING_ORDERS "Explore aggressively" item 4), each off by default:
  --skill-first     one more prompt rule: call a skill on the first reply and run a skill for every step.
  --default-time    the agent sends no max_seconds; each skill runs for its atomic task's RoboCasa horizon
                    (450 to 1050 steps, never below that task's demo length), capped by the robot time left.
  --canonicalize    the agent also names the object, target, source and direction; policy/hexashell_tool/canon.py
                    maps them onto the chosen skill's training words (pick objects: the scene's category list,
                    words only). Sentence checkpoints get a training-style sentence; other formats get
                    to_policy_text of the canonical command.
  --pointer CKPT    pointing model (policy/pointer.py): grasp and place points from the images and the (canonical)
                    names, lifted with depth. Needed for points checkpoints.
  --nav-controller STANDOFF   NavigateKitchen runs the classical base controller (policy/nav_controller.py) instead
                    of the policy: drive (A* on the fixture-footprint map) to STANDOFF metres in front of a 3D
                    target, facing it. The target is the
                    pointing model's point for the agent's target name when --pointer is given, otherwise the
                    task's navigation object from the simulator (NAV_TARGET_OBJ, an oracle point: a stand-in for
                    a strong agent's pointed target, as commands_gt gives points; logged as nav_target_source).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import time
from pathlib import Path

from policy import paths, sim
from policy.commander.open_model import Chat, LLMUnavailable, png_b64, server_url, strip_old_images

CAMS = ("left", "right", "wrist")

# the policy's skill library: the 18 atomic tasks it was trained on, with what each does
SKILLS = {
    "PickPlaceCounterToCabinet": "pick an object up from the counter and put it in a cabinet (or another spot)",
    "PickPlaceCounterToStove": "pick an object up from the counter and put it on the stove or a pan on it",
    "PickPlaceDrawerToCounter": "pick an object out of an open drawer and put it on the counter",
    "PickPlaceSinkToCounter": "pick an object out of the sink and put it on the counter (or move it into the sink)",
    "PickPlaceToasterToCounter": "pick an object out of the toaster oven and put it on the counter",
    "CoffeeSetupMug": "pick up a mug and put it under the coffee machine's dispenser",
    "OpenCabinet": "open a cabinet door",
    "OpenDrawer": "open a drawer",
    "OpenStandMixerHead": "open the stand mixer's head",
    "CloseFridge": "close the fridge door",
    "CloseToasterOvenDoor": "close the toaster oven door (or another hinged appliance door)",
    "CloseBlenderLid": "put the lid on the blender",
    "SlideDishwasherRack": "slide a dishwasher rack in or out",
    "TurnOnMicrowave": "press a start button (microwave, coffee machine)",
    "TurnOffStove": "turn a stove burner knob (on or off)",
    "TurnOnSinkFaucet": "turn the sink faucet handle (water on or off)",
    "TurnOnElectricKettle": "press the electric kettle's switch",
    "NavigateKitchen": "drive the robot's base to a place in the kitchen",
}

SYSTEM = """You command a one-armed mobile robot in a simulated kitchen. You plan; a fast learned policy moves \
the robot. The policy knows a fixed set of short skills, each started with one plain English sentence.

Skills (name: what it does):
{skills}

You see three cameras: "left" and "right" are fixed on the robot's base and look forward; "wrist" is on the gripper.

The job usually needs several skills in a row. Each turn, reply with one JSON object and nothing else:
  {{"thought": "<one or two short sentences>", "action": "run_skill", "skill": "<skill name>", \
"sentence": "<what the robot should do now, one short sentence, e.g. pick up the cup from the counter>", \
"max_seconds": <robot seconds for this skill, 5 to {max_s}>}}
or, when the job is finished:
  {{"thought": "...", "action": "done"}}
One skill does one short step (pick up an object, place it somewhere, open or close something, press, turn, \
drive). Name the objects and places as the job does. After each skill you get new images: check whether the \
step worked and repeat or correct it if not. You have {turns} replies and {robot_s:.0f} robot seconds in total."""

# reply format pieces for the full-system options (the default prompt above is unchanged without them)
NAMES_FIELDS = (', "object": "<the thing the gripper acts on: the object to pick, or the door, drawer, button, '
                'knob or handle>", "target": "<where the object goes (pick-and-place skills) or where to drive (NavigateKitchen), else omit>", '
                '"source": "<where the object is now (pick-and-place skills), else omit>", '
                '"direction": "<on, off, in, out, up or down (turn, slide, press skills), else omit>"')
SKILL_FIRST = ("\nRule: call a skill on your first reply, and use a skill for every step; the skills are the only "
               "way to move the robot.")
DEFAULT_TIME = "\nEach skill runs for its own default time; you do not set it."


def system_prompt(max_s: int, turns: int, robot_s: float, names: bool = False, skill_first: bool = False,
                  default_time: bool = False) -> str:
    s = SYSTEM.format(skills="\n".join(f"  {k}: {v}" for k, v in SKILLS.items()), max_s=max_s, turns=turns,
                      robot_s=robot_s)
    if default_time:
        s = s.replace(f', "max_seconds": <robot seconds for this skill, 5 to {max_s}>', "")
    if names:
        s = s.replace('e.g. pick up the cup from the counter>"', 'e.g. pick up the cup from the counter>"' + NAMES_FIELDS)
    if default_time:
        s += DEFAULT_TIME
    if skill_first:
        s += SKILL_FIRST
    return s


JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": ["run_skill", "done"]},
        "skill": {"type": "string", "enum": sorted(SKILLS)},
        "sentence": {"type": "string"},
        "max_seconds": {"type": "number"},
        "object": {"type": "string"},
        "target": {"type": "string"},
        "source": {"type": "string"},
        "direction": {"type": "string"},
    },
    "required": ["thought", "action"],
}


def build_command(skill: str, reply: dict, canonicalize: bool, categories=None):
    """The agent's reply -> a rua_harness Command on the chosen atomic skill's template. The verb comes from the
    skill (ATOMIC_SEEN); names, source and direction are the agent's, or the template's where the skill needs a
    field the agent left out. With `canonicalize`, everything goes onto the skill's training words (canon.py).
    Returns (command, agent's object name)."""
    from rua_harness.command import ATOMIC_SEEN, DIRECTIONS, SKILLS as VERBS, Command, Ref, validate
    t = ATOMIC_SEEN[skill]
    verb = t["skill"]
    required, optional = VERBS[verb]
    take = set(required + optional)

    def word(k):
        v = reply.get(k)
        return str(v).strip() if isinstance(v, (str, int, float)) and str(v).strip() else None
    obj, tgt, src, dirn = word("object"), word("target"), word("source"), word("direction")
    dirn = dirn.lower() if dirn and dirn.lower() in DIRECTIONS else None
    if verb == "navigate" and not tgt:
        tgt = obj          # a drive destination named as the object (before Nov 29 14:00 the template's
                           # "dishwasher" filled it: the prompt said target was for pick-and-place only)
    c = Command(skill=verb,
                object=Ref(obj or t["object"]) if "object" in take and (obj or t.get("object")) else None,
                target=Ref(tgt or t["target"]) if "target" in take and (tgt or t.get("target")) else None,
                source=src if "source" in take else None,
                direction=(dirn or t.get("direction")) if "direction" in take else None)
    if canonicalize:
        from policy.hexashell_tool.canon import canonicalize_agent_command
        c = canonicalize_agent_command(c, skill, categories)
        if c.direction is None and "direction" in required:
            c.direction = t.get("direction")
    validate(c)
    return c, obj


def parse_json(text: str):
    """The last JSON object in a reply (tolerates <think> blocks and code fences when structured output is off)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for m in reversed(list(re.finditer(r"\{", text))):
        try:
            return json.loads(text[m.start():text.rindex("}") + 1])
        except (json.JSONDecodeError, ValueError):
            continue
    return None


class CompositeEpisode:
    def __init__(self, task: str, ep: int, ckpt: str, epdir: Path, device: str = "", pointer: str = "",
                 canonicalize: bool = False):
        from policy.composite import composite_dir, composite_horizon, get_labeler_for, reset_composite
        from policy.run_skill import _runner, default_device
        self.task, self.ep, self.ckpt, self.dir = task, ep, ckpt, epdir
        self.device = device or default_device()
        _runner(ckpt, self.device)          # load the policy before the env (render corruption on the Mac)
        cfg = Path(ckpt).parent / "config.json"
        ck_cams = json.loads(cfg.read_text()).get("cams", ["left", "right"]) if cfg.exists() else ["left", "right"]
        ds = composite_dir(task)
        self.env = sim.make_env(ds, cams=list(dict.fromkeys(list(ck_cams) + list(CAMS))), depth=bool(pointer))
        self.obs = reset_composite(self.env, ds, ep)
        self.lang = self.env.get_ep_meta().get("lang", "")
        self.horizon = composite_horizon(task)
        self.labeler = get_labeler_for(self.env)        # grading only
        self.hist, self.steps, self.success, self.log = [], 0, False, []
        (epdir / "img").mkdir(parents=True, exist_ok=True)
        # full-system options: the pointing model (images and words only) and the scene's object category list
        # (episode metadata words, for canonical pick-object names; never positions)
        self.pointer = None
        if pointer:
            from policy.pointer import Pointer
            self.pointer = Pointer(pointer, device=self.device)
        self.categories = None
        if canonicalize:
            from policy.label_commands import ep_names
            self.categories = list(ep_names(self.env.get_ep_meta())["objects"].values())

    # the pointing model's helpers are the single-task episode's (policy/commander/server.py)
    from policy.commander.server import Episode as _E
    _lift, _point = _E._lift, _E._point
    del _E

    def _save_images(self):
        """Fresh camera views (with depth) of the current state, for the pointing model and lifting."""
        from policy.commander.server import CAM_NAMES
        from simlib.camera import views
        v = views(self.env, self.obs, [CAM_NAMES[c] for c in CAMS])
        self.views = {c: v[CAM_NAMES[c]] for c in CAMS}
        return {}

    def points(self, cmd) -> tuple:
        """World grasp and place points from the pointing model, reading the command's (canonical) names."""
        self._save_images()
        pcmd = {k: {"name": getattr(cmd, k).name} for k in ("object", "target") if getattr(cmd, k) is not None}
        return self._point(pcmd, None, None)

    def images(self) -> dict:
        return {c: sim.images(self.obs, [c])[0] for c in CAMS}

    def navigate(self, sentence: str, max_seconds: float, standoff: float, target=None, extra: dict | None = None):
        """NavigateKitchen through the classical base controller. target: world xyz, or None for the oracle
        point of the task's navigation object (grading-free stand-in for the agent's pointed target)."""
        from policy.composite import progress
        from policy.nav_controller import navigate
        from policy.nav_segment import NAV_TARGET_OBJ
        src = "pointer"
        if target is None:
            src = "oracle_object"
            target = self.env.sim.data.body_xpos[self.env.obj_body_id[NAV_TARGET_OBJ[self.task]]].copy()
        left = self.horizon - self.steps
        base = self.steps
        hook = ((lambda e, t: self.hist.append(self.labeler.per_step(e, base + t))) if self.labeler else None)
        r = navigate(self.env, target=target, standoff=standoff, max_steps=int(min(max_seconds * 20, left)),
                     obs=self.obs, on_step=hook, plan=True)
        self.obs, self.steps = r["obs"], self.steps + r["steps"]
        self.success = self.success or r["grading_only"]["success"]
        st = progress(self.labeler, self.hist, self.env)
        self.log.append({"skill": "NavigateKitchen", "sentence": sentence, "max_seconds": max_seconds,
                         "steps": r["steps"], "reason": r["reason"], "progress": st, "success_so_far": self.success,
                         "nav": "controller", "nav_target_source": src,
                         "nav_target": [round(float(x), 3) for x in target], **(extra or {})})
        return {"robot_seconds": r["steps"] / 20, "robot_seconds_left": (self.horizon - self.steps) / 20}

    def run_skill(self, skill: str, sentence: str, max_seconds: float, command: dict | None = None,
                  extra: dict | None = None) -> dict:
        from policy.composite import progress
        from policy.run_skill import run_skill
        left = self.horizon - self.steps
        base = self.steps
        hook = ((lambda e, t: self.hist.append(self.labeler.per_step(e, base + t))) if self.labeler else None)
        r = run_skill(self.env, sentence, max_seconds=min(max_seconds, left / 20), checkpoint=self.ckpt,
                      task=skill, obs=self.obs, on_step=hook, device=self.device, command=command,
                      stats_skill=skill)
        self.obs, self.steps = r["obs"], self.steps + r["steps"]
        self.success = self.success or r["grading_only"]["success"]
        st = progress(self.labeler, self.hist, self.env)              # grading only, never shown to the agent
        self.log.append({"skill": skill, "sentence": sentence, "max_seconds": max_seconds, "steps": r["steps"],
                         "reason": r["reason"], "progress": st, "success_so_far": self.success, "stats": r.get("stats", ""),
                         **(extra or {})})
        return {"robot_seconds": r["steps"] / 20, "robot_seconds_left": (self.horizon - self.steps) / 20}


def image_content(imgs: dict, size: int) -> list:
    parts = []
    for c in CAMS:
        parts.append({"type": "text", "text": f"{c} camera:"})
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(imgs[c], size)}})
    return parts


def run_episode(task, ep_i, ckpt, epdir: Path, chat_args: dict, img_size: int, max_calls: int, max_skill_s: float,
                wall_limit: float, keep_images: int, device: str = "", skill_first: bool = False,
                default_time: bool = False, canonicalize: bool = False, pointer: str = "", fmt: str = "sentence",
                nav_controller: float = 0.0) -> dict:
    from policy.composite import stages_done
    epdir.mkdir(parents=True, exist_ok=True)
    (epdir / "calls.jsonl").unlink(missing_ok=True)
    chat = Chat(log_path=epdir / "calls.jsonl", **chat_args)
    ep = CompositeEpisode(task, ep_i, ckpt, epdir, device=device, pointer=pointer, canonicalize=canonicalize)
    t0 = time.time()
    names = canonicalize or bool(pointer) or fmt != "sentence"
    sysmsg = system_prompt(int(max_skill_s), max_calls, ep.horizon / 20, names=names, skill_first=skill_first,
                           default_time=default_time)
    messages = [{"role": "system", "content": sysmsg},
                {"role": "user", "content": [{"type": "text", "text": f"Job: {ep.lang}\nCurrent images:"}]
                 + image_content(ep.images(), img_size)}]
    status = "max_calls"
    while chat.n < max_calls:
        if time.time() - t0 - chat.wait_seconds > wall_limit:   # slot waits and backoff do not count
            status = "wall_limit"
            break
        try:
            text = chat(messages)
        except LLMUnavailable as e:  # rate limit or outage outlasted the retries: not a result, rerun it
            status = f"invalid_llm: {e}"[:200]
            break
        except Exception as e:      # any other endpoint error: the episode ends, recorded as such
            status = f"llm_error: {type(e).__name__}: {e}"[:200]
            break
        messages.append({"role": "assistant", "content": text})
        reply = parse_json(text)
        if not isinstance(reply, dict):
            messages.append({"role": "user", "content": "That was not one JSON object. Reply with one JSON object."})
            continue
        if reply.get("action") == "done":
            status = "done"
            break
        skill, sentence = reply.get("skill"), str(reply.get("sentence") or "").strip()
        if skill not in SKILLS or not sentence:
            messages.append({"role": "user", "content": "Command refused: run_skill needs a skill from the list "
                             "and a sentence. Send a corrected reply."})
            continue
        if default_time:
            sec = paths.horizon(skill) / 20      # the atomic task's RoboCasa horizon (run_skill caps it at time left)
        else:
            try:
                sec = float(reply.get("max_seconds") or 20)
            except (TypeError, ValueError):
                sec = 20.0
            sec = max(1.0, min(sec, max_skill_s))
        command, extra = None, {}
        if names:
            from rua_harness.command import to_policy_text
            try:
                cmd, agent_obj = build_command(skill, reply, canonicalize, ep.categories)
            except ValueError as e:
                messages.append({"role": "user", "content": f"Command refused: {e}. Send a corrected reply."})
                continue
            extra = {"agent_sentence": sentence, "object": cmd.object.name if cmd.object else None,
                     "target": cmd.target.name if cmd.target else None, "source": cmd.source,
                     "direction": cmd.direction, "kv_text": to_policy_text(cmd)}
            if fmt == "sentence" and canonicalize:
                from policy.hexashell_tool.canon import training_sentence
                sentence = training_sentence(cmd, skill, agent_obj)
            if fmt != "sentence":
                g = p = None
                if ep.pointer is not None:
                    g, p, extra["pointer"] = ep.points(cmd)
                command = {"kv_text": extra["kv_text"], "grasp_world": g, "place_world": p,
                           "has": [g is not None, p is not None]}
        if nav_controller > 0 and skill == "NavigateKitchen":
            tgt = None
            if ep.pointer is not None and names:
                try:
                    g, p, _ = ep.points(cmd)
                    tgt = p if p is not None else g
                except Exception:
                    tgt = None
            r = ep.navigate(sentence, sec, nav_controller, target=tgt, extra=extra)
        else:
            r = ep.run_skill(skill, sentence, sec, command=command, extra=extra)
        if ep.success:
            status = "task_success"      # the skill stops on the success check; nothing more to do
            break
        if ep.steps >= ep.horizon:
            status = "out_of_time"
            break
        strip_old_images(messages, keep_images - 1 if keep_images > 0 else 0)
        messages.append({"role": "user", "content": [{"type": "text", "text":
                         f"The skill stopped after {r['robot_seconds']:.1f} robot seconds. Robot time left: "
                         f"{r['robot_seconds_left']:.1f} seconds. Replies left: {max_calls - chat.n}. New images:"}]
                         + image_content(ep.images(), img_size)})
    final = ep.log[-1]["progress"] if ep.log else ""
    done, n = stages_done(final) if final else (0, 0)
    (epdir / "final.json").write_text(json.dumps({"task": task, "episode": ep_i, "lang": ep.lang,
                                                  "success": int(ep.success), "status": status, "log": ep.log},
                                                 indent=1))
    ep.env.close()
    return {"success": int(ep.success), "seconds": round(time.time() - t0, 1), "llm_calls": chat.n,
            "input_tokens": chat.prompt_tokens, "output_tokens": chat.completion_tokens, "cost_usd": 0,
            "llm_seconds": round(chat.seconds, 1), "llm_retries": chat.n_retry,
            "llm_wait_seconds": round(chat.wait_seconds, 1), "robot_seconds": ep.steps / 20, "n_skill": len(ep.log),
            "progress": final, "stages_done": done, "n_stages": n, "agent_status": status, "instruction": ep.lang,
            "skills": " | ".join(l["skill"] for l in ep.log), "sentences": " | ".join(l["sentence"] for l in ep.log),
            "chain": json.dumps(ep.log)}


COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "robot_seconds", "n_skill", "progress", "stages_done",
        "n_stages", "llm_seconds", "agent_status", "model", "img_size", "max_calls", "horizon", "instruction",
        "skills", "sentences", "chain", "skill_first", "default_time", "canonicalize", "pointer", "reasoning",
        "nav_controller", "llm_retries", "llm_wait_seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--start", type=int, default=0, help="first demo scene (episode index)")
    ap.add_argument("--note", default="composite")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epdir", default=None)
    ap.add_argument("--url", default=None, help="OpenAI-compatible base URL (default: runs/vlm_server.txt)")
    ap.add_argument("--model", default="vlm")
    ap.add_argument("--api-key-env", default="", help="env var holding a Bearer key (ycrc-llm: OPENAI_API_KEY)")
    ap.add_argument("--no-schema", action="store_true", help="no structured output; parse JSON from the text")
    ap.add_argument("--reasoning-effort", default="", help="sent as reasoning_effort if set")
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--max-calls", type=int, default=15)
    ap.add_argument("--max-skill-seconds", type=float, default=40)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--keep-images", type=int, default=2)
    ap.add_argument("--wall-limit", type=float, default=3600)
    ap.add_argument("--retries", type=int, default=50, help="max HTTP retries (429/5xx/timeout, backoff with jitter)")
    ap.add_argument("--retry-budget", type=float, default=600.0, help="seconds of backoff before invalid_llm")
    ap.add_argument("--device", default="cpu", help="policy device (cpu: the GPU, if any, belongs to the LLM server)")
    ap.add_argument("--skill-first", action="store_true", help="prompt rule: a skill on the first reply and every step")
    ap.add_argument("--default-time", action="store_true", help="no agent max_seconds; each skill gets its atomic "
                    "task's RoboCasa horizon (capped by robot time left)")
    ap.add_argument("--canonicalize", action="store_true", help="agent names mapped onto the skill's training words "
                    "(policy/hexashell_tool/canon.py); sentence checkpoints get a training-style sentence")
    ap.add_argument("--pointer", default="", help="pointing model checkpoint (policy/pointer.py): points from images "
                    "and the (canonical) names; required for points checkpoints")
    ap.add_argument("--nav-controller", type=float, default=0.0, metavar="STANDOFF",
                    help="NavigateKitchen via the classical base controller, stopping STANDOFF m from the target")
    args = ap.parse_args()
    ck = Path(args.ckpt)
    fmt = json.loads((ck.parent / "config.json").read_text()).get("format", "sentence")
    if fmt not in ("sentence", "kv_text", "points_2d", "points_3d"):
        raise SystemExit(f"composite agent: checkpoint format {fmt!r} is not supported")
    if fmt.startswith("points") and not args.pointer:
        raise SystemExit("points checkpoints need --pointer (the agent sends names, the pointing model the points)")
    out = Path(args.out) if args.out else paths.REPO / "results" / f"{dt.date.today()}_agent_plus_policy_composite_{args.note}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(args.epdir) if args.epdir else paths.REPO.parent / "runs" / "composite_agent" / args.note
    extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
    chat_args = dict(url=server_url(args.url), model=args.model, max_tokens=args.max_tokens, timeout=600,
                     api_key=os.environ.get(args.api_key_env, "") if args.api_key_env else "",
                     json_schema=None if args.no_schema else JSON_SCHEMA, extra=extra, retries=args.retries,
                     retry_budget_s=args.retry_budget)
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if new:
        w.writeheader()
    from policy.composite import composite_horizon
    commit = paths.code_commit()
    for task in args.tasks:
        for i in range(args.start, args.start + args.episodes):
            r = run_episode(task, i, str(ck), root / f"{task}_{i}", chat_args, args.img_size, args.max_calls,
                            args.max_skill_seconds, args.wall_limit, args.keep_images, device=args.device,
                            skill_first=args.skill_first, default_time=args.default_time,
                            canonicalize=args.canonicalize, pointer=args.pointer, fmt=fmt,
                            nav_controller=args.nav_controller)
            row = dict(task=task, episode=i, seed=-1, code_commit=commit, format=fmt,
                       checkpoint_step=ck.stem.split("_")[-1], run_id=ck.parent.name, model=args.model,
                       img_size=args.img_size, max_calls=args.max_calls, horizon=composite_horizon(task),
                       skill_first=int(args.skill_first), default_time=int(args.default_time),
                       canonicalize=int(args.canonicalize), pointer=Path(args.pointer).parent.name if args.pointer else "",
                       reasoning=args.reasoning_effort, nav_controller=args.nav_controller, **r)
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row[k] for k in ("task", "episode", "success", "progress", "seconds", "llm_calls",
                                                   "input_tokens", "output_tokens", "n_skill", "agent_status",
                                                   "sentences")}), flush=True)
    f.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
