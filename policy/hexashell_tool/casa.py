"""run_skill inside HexaShell's RoboCasa simulator server (the server side of the 15th robot call).

Runs in HexaShell's RoboCasa Python (3.12, no torch): numpy, policy.sim and policy.hexashell_tool.wire
only. The policy itself runs in our policy service (policy/hexashell_tool/service.py, `dem` env), reached
over a Unix socket at $RUA_POLICY_SOCKET.

Each control cycle, as policy/eval.py does: render the policy's cameras at 256 (robosuite's own render,
flipped to the dataset's top-row-first orientation), build the 16-number state from the env's
observations, ask the service for a 16-step chunk, convert the first `execute` (8) actions with
policy.sim.lerobot_to_env_action and play them through CasaSim.step, so that HexaShell's step count,
horizon and success check stay its own. Stops at `max_seconds` of robot time or when HexaShell's episode
is over (the success check or the horizon). The policy has no learned stop yet.

The success flag goes back only under `grading_only`; the host must not show it to the model.
"""
from __future__ import annotations

import json
import os
import socket
import time

import numpy as np

from policy import sim as psim
from policy.hexashell_tool import wire

CONTROL_HZ = 20
MAX_SECONDS = 30.0
POLICY_SIZE = 256


class SkillRefused(Exception):
    """A call the skill will not run (nothing moved); `kind` is HexaShell's CallFailed kind."""

    def __init__(self, kind: str, text: str):
        super().__init__(text)
        self.kind, self.text = kind, text


class PolicyClient:
    def __init__(self, path: str, timeout_s: float = 600.0):
        self.path = path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout_s)
        try:
            self.sock.connect(path)
        except OSError as exc:
            raise SkillRefused("RobotError", f"run_skill: the skill model is not running ({path}: {exc})") from None
        self._info = None

    def call(self, op: str, **args) -> dict:
        wire.send(self.sock, {"op": op, **args})
        reply = wire.recv(self.sock)
        if not reply.get("ok"):
            kind = reply.get("kind", "RobotError")
            if kind == "crash":
                raise RuntimeError(f"policy service: {reply.get('error')}\n{reply.get('trace', '')}")
            raise SkillRefused(kind, str(reply.get("error")))
        return reply

    def info(self) -> dict:
        if self._info is None:
            self._info = self.call("info")
        return self._info

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


_CLIENT: PolicyClient | None = None


def client(path: str | None = None) -> PolicyClient:
    """One connection per server process, opened on first use and reopened if it broke."""
    global _CLIENT
    path = path or os.environ.get("RUA_POLICY_SOCKET", "")
    if not path:
        raise SkillRefused("RobotError", "run_skill: no skill model in this run ($RUA_POLICY_SOCKET is not set)")
    if _CLIENT is None or _CLIENT.path != path:
        _CLIENT = PolicyClient(path)
    return _CLIENT


def _drop_client() -> None:
    global _CLIENT
    if _CLIENT is not None:
        _CLIENT.close()
    _CLIENT = None


def policy_images(env, cams, size: int = POLICY_SIZE) -> np.ndarray:
    """uint8 [K, size, size, 3], dataset orientation, as policy.sim.images gives from 256 camera obs."""
    return np.stack([np.ascontiguousarray(env.sim.render(camera_name=psim.CAMERAS[c], width=size, height=size)[::-1])
                     for c in cams])


def to_world(sim, p_start) -> np.ndarray:
    """A start-frame point (HexaShell's frame) in MuJoCo world coordinates (the policy's)."""
    p = np.ones(4)
    p[:3] = np.asarray(p_start, float).reshape(3)
    return (np.linalg.inv(sim.to_start) @ p)[:3]


def run_on_casa(sim, *, skill, object=None, target=None, source=None, direction=None, instruction=None,
                object_xyz=None, target_xyz=None, max_seconds=None, execute: int = 8,
                picture_cams=("left", "right"), cap: float = MAX_SECONDS, policy: PolicyClient | None = None,
                home=None) -> dict:
    """Run one skill on HexaShell's CasaSim. `object_xyz` / `target_xyz`: start-frame points (lifted by the
    host from the model's pixels, or given by the model). Returns plain data for the server's reply.

    `home`: before the policy's first chunk, drive the arm to the task's demo frame-0 pose (policy/homing.py)
    with the env's arm controller, through CasaSim.step (so the steps count in HexaShell's episode). None (the
    default) reads $RUA_SKILL_HOME: unset or 0 is off (behaviour unchanged), 1 is on, `start` is on only for a
    call at the episode's first step; $RUA_SKILL_HOME_GRIP
    (open, keep; default open), $RUA_SKILL_HOME_LIFT (m, default 0) and $RUA_SKILL_HOME_STEPS (default 100)
    set its options. The policy's step limit is then capped by the steps left after homing."""
    t0 = time.time()
    notes: list[str] = []
    secs = MAX_SECONDS if max_seconds is None else max_seconds
    try:
        secs = float(secs)
    except (TypeError, ValueError):
        raise SkillRefused("ValueError", "run_skill: max_seconds is a number of seconds") from None
    if not secs > 0:
        raise SkillRefused("ValueError", "run_skill: max_seconds is more than 0")
    if secs > cap:
        notes.append(f"max_seconds is at most {cap:g}: it ran with {cap:g}")
        secs = cap
    left = int(sim.horizon) - int(sim.steps)
    if left <= 0 or sim.over:
        raise SkillRefused("RobotError", "run_skill: no steps left in the episode")
    limit = int(round(secs * CONTROL_HZ))
    if limit > left:
        limit = left
        notes.append(f"limited to the {left} steps left in the episode")

    pc = policy or client()
    try:
        info = pc.info()
        gw = None if object_xyz is None else to_world(sim, object_xyz)
        pw = None if target_xyz is None else to_world(sim, target_xyz)
        began = pc.call("begin", task=sim.task, skill=str(skill), object=object, target=target, source=source,
                        direction=direction, instruction=instruction,
                        grasp_world=gw, place_world=pw)
    except (wire.WireError, OSError) as exc:
        _drop_client()
        raise SkillRefused("RobotError", f"run_skill: lost the skill model ({exc})") from None
    notes += list(began.get("notes") or [])
    cams = list(info["cams"])
    env = sim.env
    if home is None:
        mode = os.environ.get("RUA_SKILL_HOME", "0")
        # "start": home only on a call at the episode's first step (policy alone through HexaShell, whose
        # scripted cell re-calls run_skill every 30 s: later calls go on from where the policy is, as in eval.py)
        home = mode not in ("", "0") and not (mode == "start" and int(sim.steps) > 0)
    home_res = None
    if home:
        from policy import homing
        hopts = dict(grip=os.environ.get("RUA_SKILL_HOME_GRIP", "open"),
                     lift=float(os.environ.get("RUA_SKILL_HOME_LIFT", "0") or 0),
                     max_steps=int(os.environ.get("RUA_SKILL_HOME_STEPS", "100") or 100))
        if isinstance(home, dict):
            hopts.update(home)

        def _hstep(a12):
            return sim.step(psim.lerobot_to_env_action(a12)) and not sim.over
        home_res = homing.drive_home(_hstep, lambda: psim.state16(env._get_observations(force_update=True)),
                                     homing.home_pose(sim.task), **hopts)
        limit = min(limit, max(int(sim.horizon) - int(sim.steps), 0))
    steps, model_s, chunks = 0, 0.0, 0
    first_rowdiff = None
    while steps < limit and not sim.over:
        obs = env._get_observations(force_update=True)
        imgs = policy_images(env, cams)
        if first_rowdiff is None:   # render sanity (about 6 clean, 25+ corrupt), as policy/eval.py records
            first_rowdiff = round(float(np.abs(np.diff(imgs[0].astype(np.int16), axis=0)).mean()), 1)
            dump = os.environ.get("RUA_SKILL_DUMP")
            if dump:   # what the policy saw first (checks against policy/eval.py's obs for the same seed)
                os.makedirs(dump, exist_ok=True)
                seed = (getattr(sim, "facts", None) or {}).get("seed", "x")
                np.savez_compressed(os.path.join(dump, f"hexa_{sim.task}_s{seed}_t{sim.steps}.npz"),
                                    images=imgs, state=psim.state16(obs), cams=np.array(cams))
        tm = time.time()
        try:
            chunk = np.asarray(pc.call("act", images=imgs, state=psim.state16(obs))["chunk"], np.float64)
            trace = os.environ.get("RUA_SKILL_TRACE")
            if trace:   # one line per chunk: step, state, first action (divergence checks against policy/eval.py)
                with open(trace, "a") as f:
                    f.write(json.dumps({"seed": (getattr(sim, "facts", None) or {}).get("seed"), "t": int(sim.steps),
                                        "state": psim.state16(obs).tolist(), "a0": chunk[0].tolist(),
                                        "img_sum": int(imgs.astype(np.int64).sum())}) + "\n")
        except (wire.WireError, OSError) as exc:
            _drop_client()
            raise RuntimeError(f"run_skill: lost the skill model mid-skill after {steps} steps ({exc})") from None
        model_s += time.time() - tm
        chunks += 1
        for a in psim.lerobot_to_env_action(chunk[:execute]):
            alive = sim.step(a)
            steps += 1
            if not alive or steps >= limit:
                break
    if sim.success:
        reason = "success_check"
    elif sim.steps >= sim.horizon:
        reason = "max_steps"
    else:
        reason = "max_seconds"
    pictures = {}
    for cam in picture_cams:   # at HexaShell's picture size, top row first, as robot.look shows them
        rgb = env.sim.render(camera_name=psim.CAMERAS[cam], width=sim.size, height=sim.size)
        pictures[cam] = np.ascontiguousarray(rgb[::-1])
    return {"words": began["words"], "format": began["format"], "notes": notes, "reason": reason,
            "steps": steps, "seconds": steps / CONTROL_HZ, "max_seconds": secs, "chunks": chunks,
            "wall_s": round(time.time() - t0, 2), "model_s": round(model_s, 2), "img_rowdiff0": first_rowdiff,
            "pictures": pictures,
            # homing (when on) goes under "policy": HexaShell's patch logs that dict in events.jsonl and does not
            # show it to the model; "steps" stays the policy's own
            "policy": {**{k: info.get(k) for k in ("run_id", "step", "format", "cams")},
                       **({"home": home_res} if home_res else {})},
            "object_world": None if gw is None else gw, "target_world": None if pw is None else pw,
            "home": home_res, "grading_only": {"success": bool(sim.success)}}


def settle_controller(robot) -> None:
    """After the policy moved the arm, HexaShell's own arm controller holds where the arm is now
    (not where its last motion ended) and keeps the gripper as the policy left it."""
    _, site = robot.site_now()
    robot.hold = site
    robot.grip_goal = robot.level()
    robot.integral = np.zeros(6)
    robot.came_from = robot.sim.arm_joints()
    robot.count_anew()
