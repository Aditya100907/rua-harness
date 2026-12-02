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
     steps used) and new images, re-points, and plans again, at most MAX_PLANS times per step.
"""
import json
from pathlib import Path

import numpy as np

from policy import sim
from policy.primitives import PRIMS

MAX_PLANS = 3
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


class LLMAgent:
    name = "llm"

    def __init__(self, pointer_ckpt: str, url: str | None, model: str, log_path: str):
        from policy.commander.open_model import Chat, server_url
        from policy.pointer import Pointer
        if not pointer_ckpt:
            raise SystemExit("--agent llm needs --prim-pointer")
        self.pointer = Pointer(pointer_ckpt)
        self.log = Path(log_path)
        self.chat = Chat(server_url(url), model, max_tokens=800, timeout=600, log_path=self.log,
                         json_schema=schema())
        self.pts: dict = {}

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
        info = pointer_command(self.pointer, env, obs, cmd, step.sentence, truth=truth)
        self.pts = {"object": cmd["grasp_world"], "destination": cmd["place_world"] if pick else None}
        self.point_info = info

    def begin_step(self, env, obs, step, grader, ps):
        self.grader, self.calls = grader, 0
        self.mag = {k: float(np.linalg.norm(v)) for k, v in ps["disp_fixture"].items()}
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
        if history:                       # a retry: look again first
            self._point(env, obs, step, self.grader)
        have = [k for k, p in self.pts.items() if p is not None]
        text = f"Instruction: {step.sentence}\nTarget points found in the images: {', '.join(have) or 'none'}."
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
        with open(self.log, "a") as f:
            f.write(json.dumps({"task": step.task, "sentence": step.sentence, "attempt": len(history) + 1,
                                "plan": items, "points": {k: None if p is None else np.round(p, 3).tolist()
                                                          for k, p in self.pts.items()},
                                "point_info": self.point_info}) + "\n")
        return items or None

    def points(self, env, view, obs, step, grader, ps, item):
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
