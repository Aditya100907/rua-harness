"""The agent for chains built from primitives (policy/prim_chain.py --agent llm).

An open language model (Qwen3-VL-8B served by vLLM, policy/slurm/vlm_server.sbatch; no paid API) chooses the
order of primitives for each chain step from the step's instruction and the robot's camera images, and the
pointing model (policy/pointer.py) gives the 3D targets from the same images and depth. Nothing here reads the
simulator's object or fixture state: targets come from images, the move distance from the training demos, and
directions from the model. Simulator truth is used only to grade (pointing error logged next to each call).

Per chain step:
  1. The pointing model marks the object point (grasp role) and, for steps that move an object, the destination
     (place role) on the camera it trusts most; depth lifts each to 3D.
  2. The model answers one JSON plan: a list of {primitive, target, direction}, where target is the object point,
     the destination point or the gripper's own position, and direction (moves, retreat) is one of six words in
     the robot's frame.
  3. The primitives run in that order (policy/prim_chain.prim_segment). A primitive ends when its rule holds or
     its time runs out; the step ends when the chain's check for it passes (as for every chain policy).
  4. If the plan ends and the step has not passed, the model sees what each primitive did (done or timed out,
     steps used) and new images, re-points, and plans again, until the step's time runs out (at most MAX_PLANS).
Agent(order, targets) also gives the mixed rows: scripted order with pointer targets (move directions from the
demos, demo_direction) and model order with simulator targets, so a loss can be split between ordering and
pointing.
"""
import json
from pathlib import Path

import numpy as np

from policy import sim
from policy.primitives import PRIMS

PROMPT_VERSION = "p2"   # p1: first prompt; p2: skill preconditions + demo default directions (Dec 2)
FACE_PLACE_TASKS = ("PickPlaceCounterToCabinet",)   # place point from the cabinet face (research D23), as W2
MAX_PLANS = 10        # plans per step (the step's time budget usually ends first)
DIRS = ("none", "toward_robot", "away_from_robot", "left", "right", "up", "down")
TARGETS = ("object", "destination", "gripper")
RETREAT_M = 0.10

SYSTEM = """You command a one-armed mobile kitchen robot through short motion primitives. A trained policy runs
each primitive; you choose the order and what each one aims at.

Primitives:
- reach: move the open gripper to the target point.
- grasp: close the gripper on what is at the target point.
- carry: move the held object to the destination point.
- pull, push, turn, lift: move the gripper (holding or touching a handle, knob, lever or door) a short distance
  in the given direction. pull is usually toward_robot, push away_from_robot, lift up.
- release: open the gripper.
- retreat: move the gripper a little away (direction, default up).
Preconditions (how the trained skills were learned): pull and lift start with the handle already grasped (reach,
grasp, then pull); push and turn start from the gripper touching the button, knob or lever, without grasping;
carry starts with the item grasped. After a release, a retreat moves the gripper clear.

Targets: "object" = the thing named in the instruction (a handle, knob, lever or item), "destination" = where an
item must go, "gripper" = the gripper's current position.
Directions are in the robot's frame: toward_robot, away_from_robot, left, right, up, down; "none" if unused.
Answer one JSON object: {"thought": short reasoning, "plan": [{"primitive", "target", "direction"}, ...]}."""


def schema() -> dict:
    item = {"type": "object", "properties": {"primitive": {"type": "string", "enum": list(PRIMS)},
                                             "target": {"type": "string", "enum": list(TARGETS)},
                                             "direction": {"type": "string", "enum": list(DIRS)}},
            "required": ["primitive", "target", "direction"]}
    return {"type": "object", "properties": {"thought": {"type": "string"},
                                             "plan": {"type": "array", "items": item, "minItems": 1, "maxItems": 8}},
            "required": ["thought", "plan"]}


def base_frame(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Robot base forward and left unit vectors (world, horizontal), from the robot's own state."""
    from scipy.spatial.transform import Rotation as R
    q = np.asarray(obs["robot0_base_quat"], float)
    m = R.from_quat(q).as_matrix()
    fwd, left = m[:, 0].copy(), m[:, 1].copy()
    fwd[2] = left[2] = 0
    return fwd / np.linalg.norm(fwd), left / np.linalg.norm(left)


def direction_vec(obs: dict, word: str) -> np.ndarray | None:
    fwd, left = base_frame(obs)
    return {"toward_robot": -fwd, "away_from_robot": fwd, "left": left, "right": -left,
            "up": np.array([0, 0, 1.0]), "down": np.array([0, 0, -1.0])}.get(word)


DEFAULT_TARGET = {"reach": "object", "grasp": "object", "carry": "destination", "release": "gripper",
                  "retreat": "gripper", "pull": "gripper", "push": "gripper", "turn": "gripper", "lift": "gripper"}
_DIR_CACHE: dict = {}


def demo_direction(task: str, move: str, n_eps: int = 60, holdout: int = 50) -> str:
    """The direction word nearest the median base-frame displacement of `move` segments in the training demos
    (target -> goal, in the robot frame at the segment start). Data only: the scripted agent's direction."""
    key = (task, move)
    if key in _DIR_CACHE:
        return _DIR_CACHE[key]
    from scipy.spatial.transform import Rotation as R
    from policy import paths
    from policy.extract_frames import episode_lengths
    from policy.prim_eval import _demo_states
    from policy.primitives import load_segments
    ds = paths.task_dir(task)
    n = len(episode_lengths(ds))
    labels = load_segments(task, None)
    disp = []
    for ep in [e for e in sorted(labels) if e < n - holdout][:n_eps]:
        segs = [sg for sg in labels[ep] if sg["name"] == move and sg.get("goal_world") is not None]
        if not segs:
            continue
        st = _demo_states(ds, ep)
        for sg in segs:
            q = st[sg["start"], 3:7]
            disp.append(R.from_quat(q).inv().apply(np.asarray(sg["goal_world"]) - np.asarray(sg["target_world"])))
    word = "none"
    if disp:
        m = np.median(np.asarray(disp), 0)
        basis = {"away_from_robot": [1, 0, 0], "toward_robot": [-1, 0, 0], "left": [0, 1, 0], "right": [0, -1, 0],
                 "up": [0, 0, 1], "down": [0, 0, -1]}
        word = max(basis, key=lambda w: float(np.dot(m, basis[w])))
    _DIR_CACHE[key] = word
    return word


def plan_order(task: str) -> tuple:
    from policy.prim_chain import plan
    return tuple(plan(task)["order"])


class Agent:
    """order: "script" (the task's usual primitive order from the training labels) or "llm" (the open model
    plans); targets: "oracle" (simulator points, prim_eval.oracle_points) or "pointer" (pointing model + depth,
    move directions from the plan or, for scripted order, from the demos). The four combinations are the rows
    P1-P4 of the multi-step table."""

    def __init__(self, order: str, targets: str, pointer_ckpt: str = "", url: str | None = None,
                 model: str = "vlm", log_path: str = "prim_agent.jsonl"):
        self.order, self.targets = order, targets
        self.name = f"{order}+{targets}"
        self.log = Path(log_path)
        self.chat = self.pointer = None
        if order == "llm":
            from policy.commander.open_model import Chat, server_url
            self.chat = Chat(server_url(url), model, max_tokens=800, timeout=600, log_path=self.log.with_suffix(".calls.jsonl"),
                             json_schema=schema())
        if targets == "pointer":
            if not pointer_ckpt:
                raise SystemExit("--targets pointer needs --prim-pointer")
            from policy.pointer import Pointer
            self.pointer = Pointer(pointer_ckpt)
        self.pts: dict = {}
        self.point_info: dict = {}

    # -- targets from images
    def _point(self, env, obs, step, grader):
        from policy.commands_gt import perfect_command
        from policy.eval_pointer import pointer_command
        pick = grader.obj is not None
        cmd = {"grasp_world": None, "place_world": None, "has": [True, pick]}
        truth = {"grasp_world": grader.target_pos(), "place_world": np.zeros(3)}
        if pick:
            pl = perfect_command(env, step.task).get("place_world")
            truth["place_world"] = np.zeros(3) if pl is None else np.asarray(pl, float)
        info = pointer_command(self.pointer, env, obs, cmd, step.sentence, truth=truth,
                               roles=("grasp",) if step.task in FACE_PLACE_TASKS else ("grasp", "place"))
        if pick and step.task in FACE_PLACE_TASKS:
            # D23: the pointer's place role misses inside cabinets (median 88 cm here); the place point comes from
            # the cabinet face it sees instead (tuned constants of eval_pointer: 0.25 m inward, z 1.85 m)
            from policy.eval_pointer import place_from_face
            r = place_from_face(env, obs, self.pointer, "Open the cabinet door.", 0.25, 1.85)
            if r["found"]:
                cmd["place_world"] = np.asarray(r["p"], float)
                info["place_err_cm"] = round(100 * float(np.linalg.norm(cmd["place_world"] - truth["place_world"])), 1)
            info["place_face_found"] = int(r["found"])
        self.pts = {"object": cmd["grasp_world"], "destination": cmd["place_world"] if pick else None}
        self.point_info = info

    def begin_step(self, env, obs, step, grader, ps):
        self.grader, self.calls = grader, 0
        self.mag = {k: float(np.linalg.norm(v)) for k, v in ps["disp_fixture"].items()}
        if self.pointer is not None:
            self._point(env, obs, step, grader)

    def _images(self, env, obs) -> list:
        from policy.commander.open_model import png_b64
        from simlib.camera import views
        v = views(env, obs, [sim.CAMERAS[c] for c in ("left", "right", "wrist")])
        out = []
        for c in ("left", "right", "wrist"):
            out += [{"type": "text", "text": f"{c} camera:"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(v[sim.CAMERAS[c]].rgb, 512)}}]
        return out

    def plan(self, env, obs, step, ps, history) -> list[dict] | None:
        if len(history) >= MAX_PLANS:
            return None
        if history and self.pointer is not None:      # a retry: look again first
            self._point(env, obs, step, self.grader)
        if self.order == "script":
            items = [{"primitive": n, "target": DEFAULT_TARGET[n],
                      "direction": demo_direction(step.task, n) if n in ("pull", "push", "turn", "lift")
                      and self.targets == "pointer" else
                      ("up" if n == "retreat" else "none")} for n in ps["order"]]
            self._log(step, history, items)
            return items
        have = [k for k, p in self.pts.items() if p is not None]
        text = f"Instruction: {step.sentence}\nTarget points found in the images: {', '.join(have) or 'none'}."
        hints = [f"{n} {demo_direction(step.task, n)}" for n in ("pull", "push", "turn", "lift")
                 if demo_direction(step.task, n) != "none"]
        if hints:
            text += ("\nIn the training demos of this kind of task the moves usually went: " + ", ".join(hints)
                     + " (use these unless the images show otherwise).")
        if history:
            text += "\nThe step is not done yet. What your earlier plans did:\n" + "\n".join(
                f"plan {i + 1}: " + ", ".join(f"{a['primitive']} ({'done' if a['done'] else 'timed out'}, "
                                             f"{a['steps']} steps)" for a in att) for i, att in enumerate(history))
            text += "\nMake a new plan from the robot's current state."
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "text", "text": text}] + self._images(env, obs)}]
        from policy.commander.open_model import parse_json
        reply = self.chat(msgs)
        self.calls += 1
        try:
            out = json.loads(reply)
        except json.JSONDecodeError:
            out = parse_json(reply) or {}
        items = [it for it in out.get("plan", []) if it.get("primitive") in PRIMS]
        self._log(step, history, items, thought=out.get("thought", ""))
        return items or None

    def _log(self, step, history, items, thought=""):
        with open(self.log, "a") as f:
            f.write(json.dumps({"agent": self.name, "prompt_version": PROMPT_VERSION, "task": step.task, "sentence": step.sentence,
                                "attempt": len(history) + 1, "plan": items, "scripted": list(plan_order(step.task)),
                                "thought": thought, "calls": self.calls,
                                "points": {k: None if p is None else np.round(p, 3).tolist() for k, p in self.pts.items()},
                                "point_info": self.point_info}) + "\n")

    def points(self, env, view, obs, step, grader, ps, item):
        if self.targets == "oracle":
            from policy.prim_eval import oracle_points
            return oracle_points(view, step.task, grader, item["primitive"], ps, obs)
        name, tw, dw = item["primitive"], item.get("target", "object"), item.get("direction", "none")
        eef = np.asarray(obs["robot0_eef_pos"], float)
        p = eef if tw == "gripper" else self.pts.get(tw)
        if p is None:
            p = eef
        d = direction_vec(obs, dw)
        if name == "carry":
            dest = self.pts.get("destination")
            return eef, (p if tw == "destination" else dest)
        if name in ("pull", "push", "turn", "lift"):
            if d is None:
                return eef, None
            return eef, eef + d * self.mag.get(name, 0.15)
        if name == "retreat":
            return eef + (d if d is not None else np.array([0, 0, 1.0])) * RETREAT_M, None
        return p, None                    # reach, grasp, release
