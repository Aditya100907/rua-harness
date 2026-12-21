"""Easy ladders: 1-, 2- and 3-step chains of atomic tasks the policy already does, in one kitchen scene.

Standing orders, "Explore aggressively" item 5. Each chain starts from a stock RoboCasa atomic env whose
scene holds every fixture the chain needs, so no step needs navigation:

  cab   base PickPlaceCounterToCabinet, its cabinet door closed after reset:
        OpenCabinet (that cabinet) -> PickPlaceCounterToCabinet -> OpenDrawer (nearest top drawer)
  sink  base PickPlaceSinkToCounter, faucet off after reset:
        TurnOnSinkFaucet -> PickPlaceSinkToCounter -> OpenCabinet (nearest door cabinet)
  fix   base TurnOnSinkFaucet (no grasps):
        TurnOnSinkFaucet -> OpenCabinet (nearest door cabinet) -> OpenDrawer (nearest top drawer)

Each step k gets its atomic task's sentence (built with the stock env's template for that fixture), the
atomic task's normalization statistics, and the atomic task's horizon as its time budget. The step's
success check is the stock check of that atomic task evaluated on the chosen fixture (privileged state,
grading and the scripted commander only):
  OpenCabinet  fixture.is_open (stock ManipulateDoor)
  OpenDrawer   every drawer joint >= 0.95 open (stock ManipulateDrawer)
  TurnOnSinkFaucet  sink water_on
  PickPlace*   the base env's own _check_success (the base env is that task)

Modes (one CSV row per episode):
  gated   scripted commander: step k+1's sentence is sent the moment step k's check passes; the chain
          stops at the first step that does not pass within its budget.
  blind   every step runs its full budget regardless, then the next sentence is sent. A step counts if
          its check holds at the end of its segment (`ever` records any time during it).
  alone<k>  step k alone in the same scene: the effects of steps < k are set by privileged reset
          (door opened, faucet on; pick-place effects are not set), robot at its start pose. This is the
          denominator of the seam factor P(k | k-1 passed) / P(k alone).
  gated_home  as gated, but before each later step (k >= 2) the arm is driven back to the pooled demo
          frame-0 pose ("default" in policy/home_poses.json, gripper opened) by policy/homing.py with the
          hand-off test's caps (100 motion steps, 1 cm / 0.05 rad, 5 still steps). Homing steps count
          against the next step's budget. Step 1 is identical to gated (no homing before it). Per later step
          the row records the homing cost, whether it hit the cap, and whether the previous step's check
          still holds after homing (prev_kept).
  gated_home_joint  as gated_home, but the arm is driven to the next task's demo median initial joint
          configuration (policy/ladder_home.py drive_joints, cap 200 motion steps), not only its gripper pose.
  gated_home_ifunsure  as gated_home, but the arm is homed before a later step only when the seed ensemble disagrees
          (needs --ens and --ens-thr-file): at the start of the step, the acting checkpoint and the --ens members
          (same recipe, other training seeds) predict an action chunk on the same observation with the step's
          sentence; if their disagreement (ens_disagreement) is above the chain's threshold, home (Cartesian, as
          gated_home), else hand over as is. Homing is a fallback here, not the solution (project plan, Nov 29).
  gated_home_base_oracle  ORACLE upper bound: as gated_home, then before an OpenCabinet / OpenDrawer step the base
          is driven (policy/nav_controller.py) to put that fixture at its stock-reset median offset, using the
          fixture's simulator pose (policy/ladder_home.py place_base), then the arm is homed again. Not the system.
  gated_home_base_seen  as gated_home_base_oracle, but the base goal comes from perception (policy/base_seen.py):
          the pointing model finds the fixture part the step's sentence names in the camera images, depth lifts
          it to 3D, a depth-plane fit around it gives the fixture's facing, and the goal puts that part at its
          perceived stock-reset offset (policy/ladder_seen_offsets.json). Not in view: turn in place to search
          (6 turns at most). Needs --pointer. The oracle goal is logged for grading only (goal_err_cm/deg).
  gated_home_base_oracle2  as gated_home_base_oracle with --starts-file policy/ladder_starts_v2.json (offsets from
          the demos' saved initial states, one cluster per side word; v1's offsets came from one kitchen) and the
          cluster whose side matches the step sentence's side word (nearest cluster when it names none). ORACLE.
  gated_home_base_seen2  as gated_home_base_seen with policy/base_seen.py place_base_seen2: every strong peak of
          the pointer's map is lifted and the nearest one in front of the robot is the fixture (v1 took the
          argmax, often a drawer beside the robot); the sentence's side word picks the offset cluster; search
          capped at 100 turning steps; oracle2 goal for grading. Needs --pointer and --starts-file.
  gated_home_base_map  fixture map at the chain start (policy/base_seen.py map_fixtures): before step 1, from the
          stock start pose, the pointer + depth locate every fixture a later cabinet / drawer step names (nearest
          candidate to the start pose, on the side the sentence names; a short in-place look-around only while one
          is missing, then face the start heading; those steps count against step 1's budget) and store each as a
          world point and facing from the robot's own odometry. At each seam: home the arm, drive the base with
          nav_controller (odometry only, no new look) so the stored part sits at its demo offset as the cameras see
          it (ladder_seen_offsets.json, side cluster from the sentence), home again; the sentence is unchanged.
          Needs --pointer and --starts-file (oracle2 goal for grading). Row: map_* columns (accuracy at the start).
  gated_home_base_map1  as gated_home_base_map, but the map is built at the first seam (after step 1 passed and
          the arm is homed), from that pose, so step 1 is untouched (research C19-2). Its cost is charged to step 2
          (home_steps of the first seam). map_* columns grade it against the seam pose.
  gated_home_restore  CONTROL (simulator state, research C19-4): Cartesian home, then put every non-robot joint
          (objects, doors, drawers, knobs) back to its chain-start value, except the joints earlier steps were meant
          to change (a done step's fixture doors / sink handles; the pick-place object). Removes step 1's side
          effects (bumped objects, half-moved doors) so step 2 sees the start scene plus step 1's intended effect.
          Row: restored (joints moved more than 1 mm / 1 deg and put back), restored_cm (largest object shift).
  gated_home_base_oracle2_plan  ORACLE (research D9): as gated_home_base_oracle2, but the base drive follows A*
          waypoints on the fixture-footprint map (nav_controller plan=True, after backing out 0.3 m) instead of a
          straight line. One change: the path. Needs --starts-file.
  alone2_oracle2, alone3_oracle2  ORACLE (research D8): as alone2/alone3 (earlier steps' effects set by the
          simulator), but first drive the base to step k's oracle2 demo pose (home_base_oracle, side-aware; needs
          --starts-file); the drive counts against step k's budget. Gives each step's reachable ceiling.
With --ens (any mode) the row also records the ensemble disagreement at the start of every step (ens_dis, before
any homing) and, after homing, again (ens_dis_post); `reset` says per later step whether the arm was homed.
In every mode the row records, at the start of each step, the arm's joint distance to that task's demo median
initial joints (joint_dist_rad) and the step fixture's offset in the robot frame (fixture_off: forward/left m,
relative yaw deg).

Start-state shift is recorded at the start of each step: base translation (m) and yaw (deg) from the
episode start, end-effector offset in the base frame against its start value (m), gripper opening.

    python -m policy.ladder --ckpt CKPT --chain cab --mode gated --seed0 2000 --episodes 70 --out x.csv
    python -m policy.ladder --probe --chain cab --episodes 20      # scene validity and distances, no policy
"""
from __future__ import annotations

import argparse
import os
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np

from policy import paths, sim

CHAINS = {
    "cab": ("PickPlaceCounterToCabinet", ["OpenCabinet", "PickPlaceCounterToCabinet", "OpenDrawer"]),
    "sink": ("PickPlaceSinkToCounter", ["TurnOnSinkFaucet", "PickPlaceSinkToCounter", "OpenCabinet"]),
    "fix": ("TurnOnSinkFaucet", ["TurnOnSinkFaucet", "OpenCabinet", "OpenDrawer"]),
}
MAX_DIST = 1.0          # a later step's fixture must be within this many metres of the robot base (else scene invalid)
COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction",
        "mode", "valid", "n_steps", "step_success", "step_ever", "step_steps", "fixtures", "fixture_dist",
        "shift_base_m", "shift_yaw_deg", "shift_eef_m", "grip0", "model_seconds", "invalid_reason",
        "fixture_base_xy", "home_steps", "home_from_cm", "home_from_deg", "home_err_cm", "home_err_deg",
        "home_cap", "prev_kept", "joint_dist_rad", "home_jfrom_rad", "fixture_off", "nav_steps", "nav_reason",
        "nav_err_m", "off_goal", "off_after_nav", "off_after_home", "arm_err_after_drive", "second_home", "drive_contacts", "tuck_err_cm", "fixture_vis", "end_nearest", "replay_from", "step_pointer", "ens_dis", "ens_dis_post", "reset", "ens_thr", "ens_members", "retry_tries",
        "search_steps", "looks", "goal_err_cm", "goal_err_deg", "seen_conf", "seen_cam", "facing_ok", "refined",
        "seen_side", "n_cands", "rank", "seen_fx_cm", "map_steps", "map_looks", "map_found", "map_err_cm",
        "map_err_deg", "map_fx_ok", "map_fx_cm", "map_psi_err", "map_facing_ok", "map_cam", "map_look", "map_z",
        "map_psi_raw_err", "restored", "restored_cm", "backoff", "nf_peak"]
HOME_MODES = ("gated_home", "gated_home_joint", "gated_home_base_oracle", "gated_home_ifunsure",
              "gated_home_base_seen", "gated_home_base_oracle2", "gated_home_base_seen2",
              "gated_home_base_map", "gated_home_base_map1", "gated_home_restore", "gated_home_base_oracle2_plan")
ORACLE_MODES = ("gated_home_base_oracle", "gated_home_base_oracle2", "gated_home_base_oracle2_plan")
SEEN_MODES = ("gated_home_base_seen", "gated_home_base_seen2", "gated_home_base_map", "gated_home_base_map1")
MAP_MODES = ("gated_home_base_map", "gated_home_base_map1")
SEEN_KEYS = ["nav_steps", "nav_reason", "nav_err_m", "off_goal", "backoff", "nf_peak", "search_steps", "looks", "goal_err_cm",
             "goal_err_deg", "seen_conf", "seen_cam", "facing_ok", "refined", "seen_side", "n_cands", "rank",
             "seen_fx_cm", "seen_query", "seen_uv", "seen_p", "seen_goal", "seen_fx_name"]
HOME_MAX_STEPS = 100    # homing caps as the hand-off test (journal Nov 29 16:00)
HOME_MAX_STEPS_FIX = 300   # chain fix 3 (RUA_SEAM_FIX): homing cap
HOME_RETRY_CM = 2.0        # chain fix 3: a homing that ends farther than this retries once with a 5 cm lift


def make_env(task: str, cams: list[str] | None, seed: int | None = None, depth: bool = False):
    """The base task's env with its dataset's own kwargs (as policy.sim.make_env)."""
    return sim.make_env(paths.task_dir(task), cams=cams, size=256, seed=seed, render=bool(cams), depth=depth)


def _base_pose(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(obs["robot0_base_pos"], float), np.asarray(obs["robot0_base_quat"], float)


def _to_base(obs: dict, p: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation as R
    bp, bq = _base_pose(obs)
    return R.from_quat(bq).inv().apply(np.asarray(p, float) - bp)


def _fx_pos(fx) -> np.ndarray:
    return np.asarray(fx.pos, float)


def _nearest(env, obs, kind: str, exclude=()):
    from robocasa.models.fixtures import FixtureType
    from robocasa.models.fixtures.cabinets import Drawer, HingeCabinet, SingleCabinet
    from robocasa.models.fixtures.fixture_utils import fixture_is_type
    bp, _ = _base_pose(obs)
    best, bd = None, 1e9
    for name, fx in env.fixtures.items():
        if fx in exclude:
            continue
        if kind == "drawer":
            ok = isinstance(fx, Drawer) and fixture_is_type(fx, FixtureType.TOP_DRAWER)
        else:
            ok = isinstance(fx, (HingeCabinet, SingleCabinet)) and fixture_is_type(fx, FixtureType.CABINET_WITH_DOOR)
        if not ok:
            continue
        d = float(np.linalg.norm((_fx_pos(fx) - bp)[:2]))
        if d < bd:
            best, bd = fx, d
    return best, bd


class Step:
    def __init__(self, task: str, sentence: str, check, pre=None, fixture=None, dist=0.0):
        self.task, self.sentence, self.check, self.pre, self.fixture, self.dist = task, sentence, check, pre, fixture, dist


def door_sentence(fx) -> str:
    from robocasa.models.fixtures.cabinets import HingeCabinet
    return f"Open the {fx.nat_lang} {'doors' if isinstance(fx, HingeCabinet) else 'door'}."


def drawer_sentence(env, obs, fx) -> str:
    # stock ManipulateDrawer: robot placed beside the drawer, sentence names the drawer's side of the robot
    return f"Open the {'left' if _to_base(obs, _fx_pos(fx))[1] > 0 else 'right'} drawer."


def drawer_open(env, fx) -> bool:
    return all(v >= 0.95 for v in fx.get_door_state(env=env).values())


def build_chain(env, chain: str, obs: dict) -> tuple[list[Step] | None, str]:
    """Resolve the chain's fixtures in the freshly reset scene and put it in its start state.
    Returns (steps, "") or (None, reason) for a scene that cannot host the chain."""
    from robocasa.models.fixtures.cabinets import HingeCabinet, SingleCabinet
    base, tasks = CHAINS[chain]
    steps: list[Step] = []
    used = []
    lang = env.get_ep_meta().get("lang", "")
    for task in tasks:
        if task == "OpenCabinet":
            if chain == "cab":
                fx, d = env.cab, float(np.linalg.norm((_fx_pos(env.cab) - _base_pose(obs)[0])[:2]))
                if not isinstance(fx, (HingeCabinet, SingleCabinet)) or not fx.door_joint_names:
                    return None, f"cab is {type(fx).__name__}"
            else:
                fx, d = _nearest(env, obs, "cabinet", used)
            if fx is None or d > MAX_DIST:
                return None, f"no door cabinet within {MAX_DIST} m ({d:.2f})"
            fx.close_door(env=env)
            steps.append(Step(task, door_sentence(fx), (lambda f: (lambda e: f.is_open(env=e)))(fx),
                              (lambda f: (lambda e: f.open_door(env=e)))(fx), fx, d))
        elif task == "OpenDrawer":
            fx, d = _nearest(env, obs, "drawer", used)
            if fx is None or d > MAX_DIST:
                return None, f"no top drawer within {MAX_DIST} m ({d:.2f})"
            fx.close_door(env=env)
            steps.append(Step(task, drawer_sentence(env, obs, fx), (lambda f: (lambda e: drawer_open(e, f)))(fx),
                              None, fx, d))
        elif task == "TurnOnSinkFaucet":
            sink = env.sink
            sink.set_handle_state(mode="off", env=env, rng=np.random.default_rng(0))
            steps.append(Step(task, "Turn on the sink faucet.",
                              lambda e: bool(e.sink.get_handle_state(env=e)["water_on"]),
                              lambda e: e.sink.set_handle_state(mode="on", env=e, rng=np.random.default_rng(1)),
                              sink, float(np.linalg.norm((_fx_pos(sink) - _base_pose(obs)[0])[:2]))))
        elif task == base:            # the base env's own pick-place task and sentence
            steps.append(Step(task, lang, lambda e: bool(e._check_success()), None, None, 0.0))
        else:
            raise ValueError(task)
        if steps[-1].fixture is not None:
            used.append(steps[-1].fixture)
    return steps, ""


def refresh(env) -> dict:
    env.sim.forward()
    if hasattr(env, "update_state"):
        env.update_state()
    return env._get_observations(force_update=True)


def shift(obs0: dict, obs: dict) -> tuple[float, float, float, float]:
    from scipy.spatial.transform import Rotation as R
    b0, q0 = _base_pose(obs0)
    b, q = _base_pose(obs)
    yaw = abs((R.from_quat(q0).inv() * R.from_quat(q)).as_euler("xyz", degrees=True)[2])
    e0 = np.asarray(obs0["robot0_base_to_eef_pos"], float)
    e = np.asarray(obs["robot0_base_to_eef_pos"], float)
    g = float(np.abs(np.asarray(obs["robot0_gripper_qpos"], float)).sum())
    return float(np.linalg.norm((b - b0)[:2])), float(yaw), float(np.linalg.norm(e - e0)), g


# command formats whose perfect command is built from simulator truth at the start of each step (policy/commands_gt.py)
POINT_FORMATS = ("kv_text", "points_2d", "points_3d", "points_3d_rgb", "points_3d_dist", "points_3d_pmdist")
DEPTH_FORMATS = ("points_3d", "points_3d_dist", "sentence_pm", "points_3d_pmdist")      # the policy input is built from live depth


class FixtureView:
    """The env, except that the step task's fixture attribute (simlib.truth.TASK_TARGETS, e.g. OpenDrawer "drawer",
    OpenCabinet "fxtr") is the fixture the chain chose for this step. The base env is another task, so it either
    lacks that attribute or holds a different fixture under it. Everything else reads through to the env."""

    def __init__(self, env, over: dict):
        self._env, self._over = env, dict(over)

    def __getattr__(self, k):
        over = self.__dict__.get("_over", {})
        if k in over:
            return over[k]
        return getattr(self.__dict__["_env"], k)


def step_env(env, step: Step):
    if step.fixture is None:          # the base env's own task: its attributes are already right
        return env
    from simlib.truth import TASK_TARGETS
    return FixtureView(env, {TASK_TARGETS[step.task]["fixture"]: step.fixture})


def set_step(runner, env, step: Step) -> dict:
    """Give the runner step k's command. Sentence checkpoints get the sentence. Point formats get the perfect command
    for the step's own fixture at this moment (grasp = the part nearest the gripper now), as eval.py gives atomic
    episodes; the simulator is read for the command only (the scripted commander's role), as in eval.py."""
    fmt = getattr(runner, "format", "sentence")
    if fmt == "pose_path":
        raise ValueError("ladder: pose_path needs a demo future; not supported")
    if fmt not in POINT_FORMATS:
        return runner.set_task(step.task, step.sentence)
    out = runner.set_task(step.task, step.sentence, env=step_env(env, step))
    runner.env = env                  # images (point maps) are read from the real env
    return out


_STEP_POINTER = {"model": None, "log": []}   # research D60: perceived per-step commands (RUA_STEP_POINTER)


def perceive_step_command(env, runner, obs, step: Step | None = None) -> None:
    """With RUA_STEP_POINTER set (a loaded pointing model in _STEP_POINTER["model"]), replace the step's perfect
    grasp/place points with the pointing model's plus depth (policy/eval_pointer.pointer_command, kv_text words, left/
    right/wrist cameras) right after the step's command is set. The perfect points are kept for grading only; each
    step's errors are appended to _STEP_POINTER["log"]. Off by default; no effect on sentence checkpoints."""
    model = _STEP_POINTER["model"]
    if model is None or getattr(runner, "cmd", None) is None:
        return
    from policy.eval_pointer import pointer_command
    true_p = np.asarray(runner.cmd["place_world"], float).copy() if runner.cmd["has"][1] else None
    info = pointer_command(model, env, obs, runner.cmd, runner.cmd["kv_text"])
    # RUA_STEP_POINTER_FACE=1 (research, D23 rule): for a cabinet place (PickPlaceCounterToCabinet) take the place
    # point from the cabinet face (eval_pointer.place_from_face, frozen D23 constants: 'Open the cabinet door.', 0.25 m
    # past the seen face, z 1.85 m); the pointing model's own place role misses inside cabinets (~90 cm). If the face
    # is not found the pointer's place point stays, as in eval_pointer --place-face.
    if (os.environ.get("RUA_STEP_POINTER_FACE") == "1" and step is not None and true_p is not None
            and step.task == "PickPlaceCounterToCabinet"):
        from policy.eval_pointer import place_from_face
        pf = place_from_face(env, obs, model, "Open the cabinet door.", 0.25, 1.85)
        info["face_found"] = int(pf["found"])
        if pf["found"]:
            runner.cmd["place_world"] = pf["p"]
            info["place_err_cm"] = round(100 * float(np.linalg.norm(np.asarray(pf["p"], float) - true_p)), 1)
    _STEP_POINTER["log"].append("/".join(f"{k}={info[k]}" for k in ("grasp_err_cm", "place_err_cm", "face_found")
                                         if k in info)
                                or "-")


_SLOG = {"on": False, "logs": []}     # D82 (--state-log): one state log per chain step's policy segment, grading only


def mark_handover(slog) -> None:
    """D85: at a step's start, the previous step's object tilt from its own step-start orientation (deg)."""
    slog.handover_tilt = None
    if _SLOG["logs"]:
        prev = _SLOG["logs"][-1][1]
        if prev.R0 is not None:
            R = np.asarray(prev.d.xmat[prev.obj_body], float).reshape(3, 3)
            slog.handover_tilt = float(np.degrees(np.arccos(np.clip((np.trace(prev.R0.T @ R) - 1) / 2, -1, 1))))


def handover_of(r: dict, k: int) -> dict | None:
    """D85 bad hand-over at step k (> 0; the gated chain counted step k-1 done): step k-1's sim check false after
    homing (prev_kept), or its object tilted > 20 deg. The 5 cm success-region test is the sim check itself."""
    if k <= 0 or k >= len(_SLOG["logs"]):
        return None
    from policy.state_log import TILT_DEG
    kept = r["prev_kept"][k - 1] if len(r.get("prev_kept", [])) >= k else None
    tilt = getattr(_SLOG["logs"][k][1], "handover_tilt", None)
    why = []
    if kept == 0:
        why.append("prev_check_false")
    if tilt is not None and tilt > TILT_DEG:
        why.append(f"tilt_{tilt:.0f}deg")
    return {"bad": bool(why), "why": " ".join(why) or (f"ok tilt {tilt:.0f}" if tilt is not None else "ok")}


EXECUTE = {"n": 8}         # actions run per chunk (--execute; GR00T N1.5 is scored with 16, as in its own harness)


def run_segment(env, runner, step: Step, obs: dict, budget: int, gated: bool, execute: int | None = None):
    """Returns (passed_at_end, ever, steps, obs, model_seconds)."""
    execute = execute or EXECUTE["n"]
    set_step(runner, env, step)
    perceive_step_command(env, runner, obs, step)
    from policy.pickplace import commander
    pp = commander(env, runner, step.task)        # pick / place checkpoints only, else None
    slog = None
    if _SLOG["on"]:
        from policy.state_log import RoboCasaStateLog
        slog = RoboCasaStateLog(step_env(env, step), step.task)
        mark_handover(slog)
        gw_ = (getattr(runner, "cmd", None) or {}).get("grasp_world")
        slog.T = None if gw_ is None else list(np.asarray(gw_, float))         # D83: T = the step's commanded point
        _SLOG["logs"].append((step.task, slog, budget))
    t, ever, ms = 0, False, 0.0
    while t < budget:
        tm = time.time()
        chunk = runner.act(obs)
        ms += time.time() - tm
        for a in sim.lerobot_to_env_action(chunk[:execute]):
            obs, _, _, _ = env.step(a)
            t += 1
            if slog is not None:
                slog.step(float(a[6]))
            if step.check(env):
                ever = True
                if gated:
                    return True, True, t, obs, ms
            if t >= budget or (pp is not None and pp.switched()):
                break
    return bool(step.check(env)), ever, t, obs, ms


RETRY_MIN_STEPS = 40      # T5: no new try when fewer steps than this are left in the step's budget


def retry_segment(caps: dict, segment=None, home=None, log: list | None = None):
    """T5 (orders Dec 18; Adi Dec 20): retry on failure, triggered by the plain per-task time cap. A step runs for
    min(cap, budget left); if its check has not passed by then, the arm is homed (home_arm, base kept) and the step
    is tried again from there with the same command, until it passes or fewer than RETRY_MIN_STEPS of the step's
    budget are left. Homing steps count against the budget, so the no-retry arm gets the same robot time per step.
    The policy's own noise differs on each try (MeanFlow samples fresh noise on every call). caps: task -> steps.
    Appends (task, tries, passed) to `log`."""
    segment = segment or run_segment
    home = home or home_arm

    def seg(env, runner, step: Step, obs: dict, budget: int, gated: bool):
        used, ms, ever, tries = 0, 0.0, False, 0
        while True:
            cap = caps.get(step.task)
            left = budget - used
            b = left if cap is None else min(int(cap), left)
            ok, ev, n, obs, m = segment(env, runner, step, obs, max(b, 1), gated)
            used, ms, ever, tries = used + n, ms + m, ever or ev, tries + 1
            if ok or cap is None or budget - used < RETRY_MIN_STEPS:
                break
            obs, hr = home(env, obs, step)
            used += int(hr.get("home_steps", hr.get("home_move_steps", 0)))
            if budget - used < RETRY_MIN_STEPS:
                break
        if log is not None:
            log.append((step.task, tries, int(ok)))
        return ok, ever, used, obs, ms
    return seg


def home_arm(env, obs: dict, step: Step | None = None, max_steps: int = HOME_MAX_STEPS) -> tuple[dict, dict]:
    """Drive the gripper to the pooled demo frame-0 pose, gripper open (policy/homing.py). Returns (obs, cost)."""
    from policy import homing
    box = {"obs": obs}
    j0 = joint_dist(env, step)

    def _step(a12):
        box["obs"] = env.step(sim.lerobot_to_env_action(a12))[0]
        return True
    fix = bool(os.environ.get("RUA_SEAM_FIX"))
    if fix:
        max_steps = max(max_steps, HOME_MAX_STEPS_FIX)
    hr = homing.drive_home(_step, lambda: sim.state16(box["obs"]), homing.home_pose(None), grip="open",
                           max_steps=max_steps)
    hr["home_cap"] = int(hr["home_move_steps"] >= max_steps)
    hr["home_retry"] = 0
    hr["home_err0_cm"] = hr["home_err_cm"]          # before any retry (logged, so the retry's effect is paired)
    if fix and hr["home_err_cm"] > HOME_RETRY_CM:
        # chain fix 3b (Dec 21, after the first rerun): a Cartesian miss ends at the same ~28.6 cm in every fix-chain
        # scene after the faucet step (the lifted retry of 2888979a did not move it), so the arm is held by its own
        # configuration, not a collision. Retry: drive the 7 joints to the next task's demo median start (robot
        # state only), then a Cartesian home
        from policy import ladder_home
        qt = ladder_home.joint_target(step.task if step is not None else "default")
        box["obs"], hj = ladder_home.drive_joints(env, box["obs"], qt)
        hr["home_joint_steps"] = hj.get("joint_steps", hj.get("home_steps", ""))
        h2 = homing.drive_home(_step, lambda: sim.state16(box["obs"]), homing.home_pose(None), grip="open",
                               max_steps=HOME_MAX_STEPS_FIX)
        hr["home_steps"] += int(hj.get("home_steps", 0) or 0)
        hr["home_retry"] = 1
        hr["home_steps"] += h2["home_steps"]
        hr["home_move_steps"] += h2["home_move_steps"]
        hr["home_err_cm"], hr["home_err_deg"] = h2["home_err_cm"], h2["home_err_deg"]
        hr["home_cap"] = int(h2["home_move_steps"] >= HOME_MAX_STEPS_FIX)
    hr["home_jfrom_rad"] = j0
    return box["obs"], hr


def joint_dist(env, step: Step | None) -> float:
    """Arm joint distance (rad, norm over 7) to the step task's demo median initial joints (robot state)."""
    from policy import ladder_home
    if env is None or step is None:
        return float("nan")
    return round(float(np.linalg.norm(ladder_home.joint_target(step.task) - ladder_home.arm_q(env))), 3)


def cart_err(obs: dict) -> tuple[float, float]:
    """Gripper distance (cm, deg) to the pooled demo frame-0 pose."""
    from policy import homing
    p = homing.home_pose(None)
    e_p, e_r = homing.pose_error(sim.state16(obs), p["pos"], p["quat"])
    return round(100 * float(np.linalg.norm(e_p)), 1), round(float(np.degrees(np.linalg.norm(e_r))), 1)


def home_arm_joint(env, obs: dict, step: Step) -> tuple[dict, dict]:
    """gated_home_joint: drive the 7 joints to the next task's demo median initial configuration."""
    from policy import ladder_home
    c0 = cart_err(obs)
    obs, hr = ladder_home.drive_joints(env, obs, ladder_home.joint_target(step.task))
    c1 = cart_err(obs)
    hr.update(home_from_cm=c0[0], home_from_deg=c0[1], home_err_cm=c1[0], home_err_deg=c1[1],
              home_jfrom_rad=hr["joint_from_rad"])
    return obs, hr


def home_base_oracle(env, obs: dict, step: Step, side_aware: bool = False, plan: bool = False) -> tuple[dict, dict]:
    """gated_home_base_oracle (ORACLE): Cartesian home; for a cabinet or drawer step, drive the base to the demo
    offset from the fixture's simulator pose, home again, and rebuild a drawer sentence for the new side.
    side_aware (gated_home_base_oracle2, with --starts-file policy/ladder_starts_v2.json): the offset cluster is
    the one whose side matches the side word of the step's sentence (nearest cluster when it names none)."""
    from policy import ladder_home
    obs, hr = home_arm(env, obs, step)
    hr.update(nav_steps=0, nav_reason="-", nav_err_m="", off_goal="-")
    if step.task in ladder_home.FIXTURE_TASKS and step.fixture is not None:
        side = ladder_home.sentence_side(step.sentence) if side_aware else None
        tuck = os.environ.get("RUA_DRIVE_TUCK", "")
        if tuck:
            # research D34b: an open door drags the arm during long seam drives (arm/door contact in 5/5 long
            # drives); tuck the arm (home pose shifted by dx,dy,dz in the base frame, same rotation) before driving
            from policy import homing
            dx, dy, dz = (float(v) for v in tuck.split(","))
            hp = homing.home_pose(None)
            tp = {"pos": (np.asarray(hp["pos"], float) + np.array([dx, dy, dz])).tolist(), "quat": hp["quat"]}
            box = {"obs": obs}

            def _st(a12):
                box["obs"] = env.step(sim.lerobot_to_env_action(a12))[0]
                return True
            tr = homing.drive_home(_st, lambda: sim.state16(box["obs"]), tp, grip="open", max_steps=HOME_MAX_STEPS)
            obs = box["obs"]
            hr["home_steps"] += tr["home_steps"]
            hr["tuck_err_cm"] = round(100 * float(np.linalg.norm(homing.pose_error(sim.state16(obs), tp["pos"],
                                                                                    tp["quat"])[0])), 1)
        obs, nr = ladder_home.place_base(env, obs, step.task, step.fixture, side=side, plan=plan)
        _ec, _ed = cart_err(obs)
        hr["arm_err_after_drive"] = f"{_ec}/{_ed}"           # D34: arm drift during the drive
        if os.environ.get("RUA_SEAM_DRIVE_LAST"):
            # D32 seam rule "drive last": the arm was homed before the drive; skip the second homing when the arm is
            # still within the homing tolerance (1 cm, 0.05 rad); else one homing and one short re-drive, no loop
            ec, ed = cart_err(obs)
            hr["arm_err_after_drive"] = f"{ec}/{ed}"
            if ec <= 1.0 and ed <= float(np.degrees(0.05)):
                h2 = {"home_steps": 0, "home_cap": 0, "home_err_cm": ec, "home_err_deg": ed}
                hr["second_home"] = 0
            else:
                obs, h2 = home_arm(env, obs, step)
                obs, nr3 = ladder_home.place_base(env, obs, step.task, step.fixture, max_steps=60, side=side)
                h2["home_steps"] += nr3["nav_steps"]
                hr["second_home"] = 1
        else:
            obs, h2 = home_arm(env, obs, step)
        hr.update(nav_backoff_steps=nr.get("nav_backoff_steps"), home2_retry=h2.get("home_retry"), home2_err0_cm=h2.get("home_err0_cm"),
                  nav_yaw_err_deg=nr.get("nav_yaw_err_deg"), n_unstick=nr.get("n_unstick"), nav_path=nr.get("nav_path"),
                  nav_goal=nr.get("goal_pose"), home2_from_cm=h2.get("home_from_cm"), home2_cap=h2.get("home_cap"),
                  home2_move_steps=h2.get("home_move_steps"))
        hr.update(nav_steps=nr["nav_steps"], nav_reason=nr["nav_reason"], nav_err_m=nr["nav_err_m"],
                  off_goal=nr["off_goal"], off_after_nav=nr.get("off_after", ""), drive_contacts=nr.get("contacts", ""))
        x1, y1, w1 = ladder_home.fixture_offset(obs, step.fixture)       # D28b: after the second homing
        hr["off_after_home"] = f"{x1:.3f}/{y1:.3f}/{np.degrees(w1):.1f}"
        if os.environ.get("RUA_NAV_REDRIVE"):
            # D28c: homing after a long drive moves the base (6 cm, 2 deg); drive again from the homed pose, home again
            obs, nr2 = ladder_home.place_base(env, obs, step.task, step.fixture, side=side)
            obs, h3 = home_arm(env, obs, step)
            hr["home_steps"] += nr2["nav_steps"] + h3["home_steps"]
            hr["nav_steps"] = f'{hr["nav_steps"]}+{nr2["nav_steps"]}'
            x1, y1, w1 = ladder_home.fixture_offset(obs, step.fixture)
            hr["off_after_home"] += f"|{x1:.3f}/{y1:.3f}/{np.degrees(w1):.1f}"
        hr["home_steps"] += nr["nav_steps"] + h2["home_steps"]
        hr["home_cap"] = int(hr["home_cap"] or h2["home_cap"])
        hr["home_err_cm"], hr["home_err_deg"] = h2["home_err_cm"], h2["home_err_deg"]
        if step.task == "OpenDrawer":
            step.sentence = drawer_sentence(env, obs, step.fixture)
    return obs, hr


def home_base_seen(env, obs: dict, step: Step, pointer=None, v2: bool = False) -> tuple[dict, dict]:
    """gated_home_base_seen: Cartesian home; for a cabinet or drawer step, find the fixture part the sentence names
    in the images, drive the base to its perceived demo offset (policy/base_seen.py), home again, and rebuild a
    drawer sentence from the side the part is seen on. step.fixture is passed only to log the oracle goal."""
    from policy import base_seen, ladder_home
    if pointer is None:
        raise ValueError("gated_home_base_seen needs a pointing model (--pointer)")
    obs, hr = home_arm(env, obs, step)
    hr.update({k: "" for k in SEEN_KEYS}, nav_steps=0, nav_reason="-", off_goal="-")
    if step.task in ladder_home.FIXTURE_TASKS:
        place = base_seen.place_base_seen2 if v2 else base_seen.place_base_seen
        obs, nr = place(env, obs, step.task, step.sentence, pointer, fx=step.fixture)
        obs, h2 = home_arm(env, obs, step)
        hr.update({k: nr.get(k, "") for k in SEEN_KEYS})
        hr["home_steps"] += nr["nav_steps"] + h2["home_steps"]
        hr["home_cap"] = int(hr["home_cap"] or h2["home_cap"])
        hr["home_err_cm"], hr["home_err_deg"] = h2["home_err_cm"], h2["home_err_deg"]
        if step.task == "OpenDrawer" and nr["seen_side"]:
            step.sentence = f"Open the {nr['seen_side']} drawer."
    return obs, hr


def home_base_map(env, obs: dict, step: Step) -> tuple[dict, dict]:
    """gated_home_base_map: Cartesian home; for a cabinet or drawer step, drive the base so the part stored in the
    chain-start map (step.map_entry) sits at its offset, using odometry only; home again. step.fixture is passed
    only to log the oracle2 goal."""
    from policy import base_seen, ladder_home
    obs, hr = home_arm(env, obs, step)
    hr.update({k: "" for k in SEEN_KEYS}, nav_steps=0, nav_reason="-", off_goal="-")
    if step.task in ladder_home.FIXTURE_TASKS:
        side = ladder_home.sentence_side(step.sentence)
        obs, nr = base_seen.place_base_map(env, obs, step.task, getattr(step, "map_entry", None), side,
                                           fx=step.fixture)
        obs, h2 = home_arm(env, obs, step)
        hr.update({k: nr.get(k, "") for k in SEEN_KEYS})
        hr["home_steps"] += nr["nav_steps"] + h2["home_steps"]
        hr["home_cap"] = int(hr["home_cap"] or h2["home_cap"])
        hr["home_err_cm"], hr["home_err_deg"] = h2["home_err_cm"], h2["home_err_deg"]
    return obs, hr


def fixture_kind(fx) -> tuple:
    from robocasa.models.fixtures.cabinets import Drawer, HingeCabinet, SingleCabinet
    return (Drawer,) if isinstance(fx, Drawer) else (HingeCabinet, SingleCabinet)


def map_grade(env, obs: dict, step: Step, entry: dict) -> dict:
    """GRADING ONLY (simulator state): the map entry's goal against the oracle2 goal at the start pose (cm, deg),
    whether the nearest fixture of the step's kind to the mapped point (3D, fixture centres) is the step's
    fixture, and the mapped point's horizontal distance to that fixture's centre (cm)."""
    from policy import base_seen, ladder_home
    if not entry["found"] or step.fixture is None:
        return {"err_cm": "", "err_deg": "", "fx_ok": 0, "fx_cm": "", "psi_err": ""}
    bxy, _ = base_seen.base_pose(obs)
    side = ladder_home.sentence_side(step.sentence)
    _, g = base_seen.map_goal(step.task, entry, bxy, side)
    cm, deg = base_seen.goal_error(g, base_seen.oracle_goal(step.task, obs, step.fixture, side=side))
    kinds = fixture_kind(step.fixture)
    near = min((fx for fx in env.fixtures.values() if isinstance(fx, kinds)),
               key=lambda fx: float(np.linalg.norm(_fx_pos(fx) - entry["p"])))
    return {"err_cm": cm, "err_deg": deg, "fx_ok": int(near is step.fixture),
            "fx_cm": round(100 * float(np.linalg.norm((_fx_pos(step.fixture) - entry["p"])[:2])), 1),
            # the fixture's outward facing is its yaw - 90 deg (demo offsets: robot yaw = fixture yaw + 90 deg)
            "psi_err": round(float(np.degrees(base_seen.wrap(entry["psi"] - float(step.fixture.rot) + np.pi / 2))), 1)}


def build_map(env, obs: dict, steps: list, pointer) -> tuple[dict, dict]:
    """gated_home_base_map, before step 1: map the fixtures of the later cabinet / drawer steps, attach each entry
    to its step (step.map_entry), grade it (simulator, logged only). Returns (obs, row fields)."""
    from policy import base_seen, ladder_home
    items = [(i, s.task, s.sentence) for i, s in enumerate(steps) if i > 0 and s.task in ladder_home.FIXTURE_TASKS]
    obs0 = obs
    obs, fmap, cost = base_seen.map_fixtures(env, obs, items, pointer)
    out = {"map_steps": cost["map_steps"], "map_looks": cost["map_looks"]}
    cols = {k: [] for k in ("found", "err_cm", "err_deg", "fx_ok", "fx_cm", "psi_err", "facing_ok", "cam", "look",
                            "z", "psi_raw_err")}
    for i, s in enumerate(steps):
        e = fmap.get(i)
        if e is None:
            for k in cols:
                cols[k].append("-")
            continue
        s.map_entry = e
        g = map_grade(env, obs0, s, e)
        cols["found"].append(int(e["found"]))
        for k in ("err_cm", "err_deg", "fx_ok", "fx_cm", "psi_err"):
            cols[k].append(g[k])
        cols["facing_ok"].append(e["facing_ok"]); cols["cam"].append(e["cam"]); cols["look"].append(e["look"])
        cols["z"].append(round(float(e["p"][2]), 3) if e["found"] else "")
        cols["psi_raw_err"].append(round(float(np.degrees(base_seen.wrap(e["psi_raw"] - float(s.fixture.rot)
                                                                         + np.pi / 2))), 1) if e["found"] else "")
    out.update({f"map_{k}": ",".join(str(x) for x in v) for k, v in cols.items()})
    return obs, out


HOMERS = {"gated_home": home_arm, "gated_home_joint": home_arm_joint, "gated_home_base_oracle": home_base_oracle,
          "gated_home_ifunsure": home_arm, "gated_home_base_seen": home_base_seen,
          "gated_home_base_oracle2": lambda e, o, s: home_base_oracle(e, o, s, side_aware=True),
          "gated_home_base_oracle2_plan": lambda e, o, s: home_base_oracle(e, o, s, side_aware=True, plan=True),
          "gated_home_base_seen2": lambda e, o, s: home_base_seen(e, o, s, None, v2=True),   # main() binds the pointer
          "gated_home_base_map": home_base_map, "gated_home_base_map1": home_base_map,
          "gated_home_restore": home_arm}                                    # main() binds the restore


ROBOT_PREFIXES = ("robot0_", "mobilebase0_", "gripper0_")
_QSIZE = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}       # mujoco joint type -> (qpos, dof) sizes


def scene_joints(env) -> dict:
    """{joint name: qpos copy} for every non-robot joint (objects, fixture doors, drawers, knobs)."""
    m, d = env.sim.model, env.sim.data
    out = {}
    for j in range(m.njnt):
        name = m.joint_id2name(j)
        if name is None or name.startswith(ROBOT_PREFIXES):
            continue
        a, n = int(m.jnt_qposadr[j]), _QSIZE[int(m.jnt_type[j])][0]
        out[name] = np.array(d.qpos[a:a + n], copy=True)
    return out


def step_keep(env, step: Step) -> set:
    """Joints a done step was meant to change: its fixture's joints (doors, drawer slide, sink handles), or for the
    base pick-place task the object it moves."""
    if step.fixture is not None:
        pre = step.fixture.name
        return {n for n in scene_joints(env) if n.startswith(pre)}
    return {n for name, o in getattr(env, "objects", {}).items() if name == "obj" for n in o.joints}


def restore_scene(env, q0: dict, keep: set, tol: float = 1e-3) -> tuple[list, float]:
    """Set every joint of q0 not in keep back to its q0 value (velocities zeroed) when it moved more than tol.
    Returns (restored joint names, largest free-joint position shift in cm)."""
    m, d = env.sim.model, env.sim.data
    done, big = [], 0.0
    for name, q in q0.items():
        if name in keep:
            continue
        j = m.joint_name2id(name)
        a, b = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        nq, nv = _QSIZE[int(m.jnt_type[j])]
        if float(np.max(np.abs(d.qpos[a:a + nq] - q))) <= tol:
            continue
        if nq == 7:
            big = max(big, 100 * float(np.linalg.norm(d.qpos[a:a + 3] - q[:3])))
        d.qpos[a:a + nq] = q
        d.qvel[b:b + nv] = 0
        done.append(name)
    env.sim.forward()
    return done, round(big, 1)


def restore_homer(home=None, keep_fn=None, restore=None):
    """gated_home_restore homer factory. Returns (homer, ctx); per episode set ctx["steps"] and ctx["q0"]
    (scene_joints at the chain start). Home the arm, then restore everything earlier steps were not meant to move."""
    home = home or home_arm
    keep_fn = keep_fn or step_keep
    restore = restore or restore_scene
    ctx = {"steps": None, "q0": None}

    def homer(env, obs, step):
        obs, hr = home(env, obs, step)
        k = ctx["steps"].index(step)
        keep = set().union(*[keep_fn(env, s) for s in ctx["steps"][:k]]) if k else set()
        names, cm = restore(env, ctx["q0"], keep)
        hr["restored"] = len(names)
        hr["restored_cm"] = cm
        return (refresh(env) if names else obs), hr
    return homer, ctx


def map_at_first_seam(pointer, build=None, home=None, place=None):
    """gated_home_base_map1 homer factory. Returns (homer, ctx). Before each episode set ctx["steps"] = the chain's
    steps and ctx["mrow"] = None. At the first seam: home the arm, build the fixture map from there (build_map),
    then place the base as gated_home_base_map; the map's steps count in that seam's home_steps."""
    build = build or build_map
    home = home or home_arm
    place = place or home_base_map
    ctx = {"steps": None, "mrow": None}

    def homer(env, obs, step):
        extra = 0
        if ctx["mrow"] is None:
            obs, h0 = home(env, obs, step)
            obs, mrow = build(env, obs, ctx["steps"], pointer)
            ctx["mrow"] = mrow
            extra = h0["home_steps"] + mrow["map_steps"]
        obs, hr = place(env, obs, step)
        hr["home_steps"] += extra
        return obs, hr
    return homer, ctx


def ens_disagreement(chunks_norm) -> float:
    """Mean over member pairs of the RMS difference of their predicted action chunks ([M, 16, D] in the acting
    checkpoint's normalized action units, constant dimensions already dropped)."""
    c = np.asarray(chunks_norm, float)
    m = len(c)
    d = [np.sqrt(((c[i] - c[j]) ** 2).mean()) for i in range(m) for j in range(i + 1, m)]
    return float(np.mean(d)) if d else float("nan")


class Ensemble:
    """The acting runner plus member runners (other training seeds). disagree(obs, step): every member predicts a
    chunk for the step's sentence on the same observation; returns ens_disagreement. Reads the observation only."""

    def __init__(self, runner, members):
        self.runner, self.members = runner, list(members)

    def __call__(self, env, obs: dict, step: Step) -> float:
        rs = [self.runner] + self.members
        for r in rs:
            set_step(r, env, step)
        qa = self.runner.quant[1]
        ch = np.stack([qa.normalize(np.asarray(r.act(obs))) for r in rs])
        return round(ens_disagreement(ch[:, :, qa.valid]), 4)


def measure(env, obs: dict, step: Step) -> dict:
    """Start-of-step robot state: joint distance to the task's demo start, fixture offset in the robot frame."""
    from policy import ladder_home
    off = "-"
    if step.fixture is not None and hasattr(step.fixture, "rot"):
        x, y, w = ladder_home.fixture_offset(obs, step.fixture)
        off = f"{x:.2f}/{y:.2f}/{np.degrees(w):.0f}"
    return {"jd": joint_dist(env, step), "off": off, "vis": fixture_vis(env, step)}


def fixture_vis(env, step: Step) -> str:
    """D33 (grading only): cameras (l, r) in whose image the step fixture's centre projects in front of the camera
    and inside the frame at step start (no occlusion test). '-' without a fixture."""
    if env is None or step.fixture is None:
        return "-"
    try:
        from simlib.camera import camera_K, camera_T, world_to_pixel
        out = ""
        for tag, c in (("l", "left"), ("r", "right")):
            name = sim.CAMERAS[c]
            (u, v), z = world_to_pixel(np.asarray(step.fixture.pos, float), camera_K(env.sim, name, 256, 256),
                                       camera_T(env.sim, name))
            if z > 0 and 0 <= u < 256 and 0 <= v < 256:
                out += tag
        return out or "none"
    except Exception:
        return "?"


def end_nearest(env, obs: dict, steps: list, k: int) -> str:
    """D33 (grading only): at the end of step k, the cabinet/drawer fixture nearest the gripper and its distance,
    plus the distance to step k's own fixture and to the fixture of the step before (cm)."""
    try:
        from robocasa.models.fixtures.cabinets import Drawer, HingeCabinet, SingleCabinet
        e = np.asarray(obs["robot0_eef_pos"], float)
        cands = [fx for fx in env.fixtures.values() if isinstance(fx, (Drawer, HingeCabinet, SingleCabinet))]
        near = min(cands, key=lambda fx: float(np.linalg.norm(np.asarray(fx.pos, float) - e)))
        d = lambda fx: round(100 * float(np.linalg.norm(np.asarray(fx.pos, float) - e)), 1) if fx is not None else ""
        tgt = steps[k].fixture
        prev = steps[k - 1].fixture if k > 0 else None
        tag = "target" if near is tgt else ("prev_step" if near is prev else "other")
        return f"{tag}:{near.name}:{d(near)}|target:{d(tgt)}|prev:{d(prev)}"
    except Exception as ex:
        return f"?{type(ex).__name__}"


_STATE_SEED = {"seed": None, "chain": ""}   # research D52: the chain seed whose step-start states are saved


def save_step_state(env, i: int, used: int) -> None:
    """RUA_SAVE_STEP_STATES=DIR: save the full simulator state at a step start (after homing and base placement,
    right before the policy acts) as DIR/<chain>_<seed>_<i>.npz (state, steps already used). Off by default. The chain
    is in the name: chains share seed numbers (a first version without it let cab states overwrite fix states)."""
    out = os.environ.get("RUA_SAVE_STEP_STATES", "")
    if not out or _STATE_SEED["seed"] is None:
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / f"{_STATE_SEED['chain']}_{_STATE_SEED['seed']}_{i}.npz", state=np.asarray(env.sim.get_state().flatten()),
             used=np.int64(used))


def load_step_state(env, chain: str, seed: int, i: int):
    """Set the simulator to a saved step-start state (RUA_REPLAY_DIR/<chain>_<seed>_<i>.npz). Returns steps used, or None
    when no state was saved (that step was never reached)."""
    f = Path(os.environ.get("RUA_REPLAY_DIR", "")) / f"{chain}_{seed}_{i}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    env.sim.set_state_from_flattened(z["state"])
    env.sim.forward()
    return int(z["used"])


def run_chain(env, runner, todo: list, obs: dict, gated: bool, home: bool, budget=None, segment=None,
              homer=None, measure_fn=None, ens_fn=None, thr: float | None = None, first_used: int = 0):
    """Run the steps in order; with `home`, home the arm before every step after the first (homer(env, obs, step),
    default Cartesian home_arm). With `ens_fn(env, obs, step) -> disagreement`, log it at every step start (before
    homing, and again after homing); with `thr` as well (gated_home_ifunsure), home before a later step only when
    the disagreement is above thr. Returns (obs, per-step dict of lists). `budget(task)`, `segment`, `homer`,
    `measure_fn` and `ens_fn` are injectable for tests. first_used: steps already spent before step 1 (the
    chain-start map's look-around), counted against step 1's budget."""
    budget = budget or paths.horizon
    segment = segment or run_segment
    homer = homer or home_arm
    measure_fn = measure_fn or measure
    obs0 = obs
    if thr is not None and ens_fn is None:
        raise ValueError("a disagreement threshold needs ens_fn")
    r = {k: [] for k in ("succ", "ever", "nst", "sh", "home", "prev_kept", "meas", "ens", "ens_post", "reset")}
    ms = 0.0
    for i, s in enumerate(todo):
        used = first_used if i == 0 else 0
        d = ens_fn(env, obs, s) if ens_fn is not None else None
        r["ens"].append(d)
        post = None
        if home and i > 0:
            do = thr is None or d > thr
            if do:
                obs, hr = homer(env, obs, s)
                used = hr["home_steps"]
                post = ens_fn(env, obs, s) if ens_fn is not None else None
            else:
                hr = {"home_steps": 0, "home_cap": 0}
            r["home"].append(hr)
            r["reset"].append(int(do))
            r["prev_kept"].append(int(bool(todo[i - 1].check(env))))
        r["ens_post"].append(post)
        r["meas"].append(measure_fn(env, obs, s))
        r["sh"].append(shift(obs0, obs))
        save_step_state(env, i, used)
        ok, ev, n, obs, m = segment(env, runner, s, obs, max(budget(s.task) - used, 1), gated)
        r["succ"].append(int(ok)); r["ever"].append(int(ev)); r["nst"].append(n + used); ms += m
        if gated and not ok:
            break
    r["ms"] = ms
    return obs, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--groot", default="", help="host:port of a policy/groot.py server: run GR00T instead of --ckpt "
                    "(sentence command per step; noise seeded by the chain seed)")
    ap.add_argument("--execute", type=int, default=8, help="actions run per predicted chunk")
    ap.add_argument("--retry-caps", default="", help="T5: JSON task -> step cap; a step not passed by its cap is "
                    "retried from a homed arm within the same budget (retry_segment)")
    ap.add_argument("--chain", required=True, choices=sorted(CHAINS))
    ap.add_argument("--mode", default="gated", help="gated | gated_home | gated_home_joint | gated_home_base_oracle "
                                                    "| blind | alone1 | alone2 | alone3")
    ap.add_argument("--n-steps", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=2000)
    ap.add_argument("--episodes", type=int, default=70)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--probe", action="store_true", help="scene validity, fixture distances and sentences only")
    ap.add_argument("--map-probe", action="store_true", help="gated_home_base_map: build and grade the chain-start "
                    "map only (no policy); rule tuning on seeds 7000+")
    ap.add_argument("--ens", nargs="*", default=[], help="member checkpoints (other training seeds) for ensemble "
                                                         "disagreement at every step start")
    ap.add_argument("--ens-thr-file", default="", help="JSON {chain: threshold} for gated_home_ifunsure")
    ap.add_argument("--pointer", default="", help="pointing model checkpoint (gated_home_base_seen)")
    ap.add_argument("--starts-file", default="", help="fixture offsets / joints file for the oracle and seen modes "
                    "(default policy/ladder_starts.json, v1; the v2 modes need policy/ladder_starts_v2.json)")
    ap.add_argument("--video-dir", default="", help="D81 failure notes: save each episode as mp4 (left + right + "
                    "wrist views, every 2nd env step) to <dir>/<chain>_seed<seed>_<ok|fail>.mp4")
    ap.add_argument("--state-log", action="store_true", help="D82: per-step simulator state for each chain step's "
                    "policy segment, stage label of the first failed step (grading only)")
    ap.add_argument("--seeds-file", default="", help="JSON {chain: [seeds]}: run exactly these seeds "
                                                     "(episode = seed - seed0), not seed0..seed0+episodes-1")
    args = ap.parse_args()

    import torch
    base, tasks = CHAINS[args.chain]
    tasks = tasks[:args.n_steps]
    runner = None
    if args.map_probe:
        args.mode = "gated_home_base_map"
    EXECUTE["n"] = args.execute
    retry_caps = {k: float(v) for k, v in json.loads(Path(args.retry_caps).read_text()).items()} if args.retry_caps else {}
    if args.groot and not args.probe and not args.map_probe:
        from policy.groot import GrootRunner
        runner = GrootRunner(args.groot)
    elif not args.probe and not args.map_probe:
        from policy.eval import PolicyRunner
        runner = PolicyRunner(args.ckpt, device=args.device)      # load before the env (Mac render note in run_skill)
    ens_fn, thr = None, None
    if args.ens and runner is not None:
        ens_fn = Ensemble(runner, [PolicyRunner(c, device=args.device) for c in args.ens])
    if args.mode == "gated_home_ifunsure":
        if ens_fn is None or not args.ens_thr_file:
            raise SystemExit("gated_home_ifunsure needs --ens and --ens-thr-file")
        thr = float(json.loads(Path(args.ens_thr_file).read_text())[args.chain])
    seen = args.mode in SEEN_MODES
    if args.starts_file:
        from policy import ladder_home
        ladder_home.set_starts_file(args.starts_file)
    elif (args.mode.endswith("2") or "oracle2" in args.mode or args.mode in MAP_MODES) and args.mode in HOME_MODES:
        raise SystemExit(f"{args.mode} needs --starts-file (policy/ladder_starts_v2.json)")
    homer = HOMERS.get(args.mode)
    if args.mode.startswith("alone") and args.mode.endswith("_oracle2") and not args.starts_file:
        raise SystemExit(f"{args.mode} needs --starts-file (policy/ladder_starts_v2.json)")
    if args.mode == "gated_home_restore":
        homer, restore_ctx = restore_homer()
    if os.environ.get("RUA_STEP_POINTER"):
        from policy.pointer import Pointer
        _STEP_POINTER["model"] = Pointer(os.environ["RUA_STEP_POINTER"], device=args.device)
    if seen:
        if not args.pointer:
            raise SystemExit("gated_home_base_seen needs --pointer")
        from policy.pointer import Pointer
        pointer = Pointer(args.pointer, device=args.device)
        v2 = args.mode == "gated_home_base_seen2"
        if args.mode == "gated_home_base_map1":
            homer, map1_ctx = map_at_first_seam(pointer)
        elif args.mode != "gated_home_base_map":
            homer = lambda e, o, s: home_base_seen(e, o, s, pointer, v2=v2)      # noqa: E731
    cams = {"left", "right", "wrist"} if seen else {"left", "right"}
    if args.map_probe:
        env = make_env(base, sorted(cams), depth=True)
    else:
        env = make_env(base, None if args.probe else sorted(set(runner.cams) | cams), depth=(seen or (runner is not None and runner.format in DEPTH_FORMATS)) and not args.probe)
    VID = {"frames": None, "n": 0}
    if args.video_dir:      # D81: one wrapper on env.step, so every policy, homing and drive step is recorded
        vcams = [c for c in ("left", "right", "wrist") if c in (set(runner.cams) | cams)]
        _st0 = env.step

        def _vstep(a, _s=_st0):
            out = _s(a)
            if VID["frames"] is not None and VID["n"] % 2 == 0:
                VID["frames"].append(np.concatenate(list(sim.images(out[0], vcams)), axis=1))
            VID["n"] += 1
            return out
        env.step = _vstep
    step_ckpt = ""
    if args.ckpt:
        import re
        m = re.search(r"ckpt_(\d+)", args.ckpt)
        step_ckpt = str(int(m.group(1))) if m else ""
    commit = paths.code_commit()
    w, done = None, set()
    if args.out and Path(args.out).exists():          # resume after a preemption: skip seeds already written
        done = {int(r["seed"]) for r in csv.DictReader(open(args.out))}
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        f = open(out, "a", newline="")
        d82c = ["d82_step", "d82_task"] + [f"d82_{c}" for c in __import__("policy.state_log", fromlist=["x"]).LABEL_COLS]
        w = csv.DictWriter(f, fieldnames=COLS + (d82c if args.state_log else []), extrasaction="ignore")
        if new:
            w.writeheader()
    seed_list = [args.seed0 + i for i in range(args.episodes)]
    if args.seeds_file:
        seed_list = [int(x) for x in json.loads(Path(args.seeds_file).read_text())[args.chain]]
    for seed in seed_list[args.shard::args.nshards]:
        i = seed - args.seed0
        if seed in done:
            continue
        t0 = time.time()
        torch.manual_seed(seed)
        if runner is not None and hasattr(runner, "episode_seed"):
            runner.episode_seed = seed            # GR00T's noise (policy/groot.py): per chain seed, not per shard
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        VID["frames"], VID["n"] = ([] if args.video_dir else None), 0
        _SLOG["on"], _SLOG["logs"] = bool(args.state_log), []
        steps, why = build_chain(env, args.chain, obs)
        row = dict(task=f"ladder_{args.chain}", episode=i, seed=seed, llm_calls=0, input_tokens=0, output_tokens=0,
                   cost_usd=0, code_commit=commit, checkpoint_step=step_ckpt, format=runner.format if runner else "",
                   run_id=args.note or "ladder", mode=args.mode, n_steps=len(tasks), invalid_reason=why)
        if steps is None:
            row.update(valid=0, success=0, steps=0, seconds=round(time.time() - t0, 2))
            print(json.dumps({k: row[k] for k in ("episode", "seed", "valid", "invalid_reason")}), flush=True)
            if w:
                w.writerow(row); f.flush()
            continue
        steps = steps[:len(tasks)]
        obs = refresh(env)
        row.update(valid=1, instruction=" | ".join(s.sentence for s in steps),
                   fixtures=";".join(type(s.fixture).__name__ + ":" + s.fixture.name if s.fixture is not None else "-"
                                     for s in steps),
                   fixture_dist=";".join(f"{s.dist:.2f}" for s in steps))
        if args.probe:
            row.update(success=0, steps=0, seconds=round(time.time() - t0, 2),
                       step_success=",".join(str(int(s.check(env))) for s in steps))
            print(json.dumps({k: row.get(k) for k in ("episode", "seed", "instruction", "fixtures", "fixture_dist",
                                                      "step_success")}), flush=True)
            if w:
                w.writerow(row); f.flush()
            continue
        row["fixture_base_xy"] = ";".join(
            "%.2f,%.2f" % tuple(_to_base(obs, _fx_pos(s.fixture))[:2]) if s.fixture is not None else "-" for s in steps)
        first_used = 0
        if args.mode == "gated_home_base_map1":
            map1_ctx.update(steps=steps, mrow=None)
        if args.mode == "gated_home_restore":
            restore_ctx.update(steps=steps, q0=scene_joints(env))
        if args.mode == "gated_home_base_map":
            obs, mrow = build_map(env, obs, steps, pointer)
            row.update(mrow)
            first_used = mrow["map_steps"]
            if args.map_probe:
                row.update(success=0, steps=first_used, seconds=round(time.time() - t0, 2))
                print(json.dumps({k: row.get(k) for k in ("seed", "instruction", "fixture_base_xy", "map_steps",
                                  "map_found", "map_err_cm", "map_err_deg", "map_fx_ok", "map_fx_cm", "map_psi_err",
                                  "map_cam")}),
                      flush=True)
                if w:
                    w.writerow(row); f.flush()
                continue
        _STATE_SEED["seed"], _STATE_SEED["chain"] = seed, args.chain
        _STEP_POINTER["log"] = []
        if args.mode.startswith("replay"):     # research D52: step k alone from a saved chain step-start state
            k = int(args.mode[6:]) - 1
            used = load_step_state(env, args.chain, seed, k)
            if used is None:
                row.update(valid=0, invalid_reason="no saved state", success=0, steps=0,
                           seconds=round(time.time() - t0, 2))
                if w:
                    w.writerow(row); f.flush()
                continue
            obs, first_used = refresh(env), used
            todo, gated = [steps[k]], True
            row["replay_from"] = os.environ.get("RUA_REPLAY_DIR", "")
        elif args.mode.startswith("alone"):
            k = int(args.mode.split("_")[0][5:]) - 1
            for s in steps[:k]:
                if s.pre is not None:
                    s.pre(env)
            obs = refresh(env)
            if args.mode.endswith("_oracle2"):    # D8: step k alone, base at its oracle2 demo pose (ORACLE)
                obs, hr = home_base_oracle(env, obs, steps[k], side_aware=True)
                first_used = hr["home_steps"]
                row.update({c: hr.get(c, "") for c in ("home_steps", "nav_steps", "nav_reason", "nav_err_m",
                                                        "off_goal")})
            todo, gated = [steps[k]], True
            pre_ok = all(s.check(env) for s in steps[:k] if s.pre is not None)
            row["invalid_reason"] = "" if pre_ok else "precondition not set"
        else:
            todo, gated = steps, args.mode == "gated" or args.mode in HOME_MODES
        rlog = []
        seg = retry_segment(retry_caps, log=rlog) if retry_caps else None
        obs, r = run_chain(env, runner, todo, obs, gated, home=args.mode in HOME_MODES,
                           homer=homer, ens_fn=ens_fn, thr=thr, first_used=first_used, segment=seg)
        if retry_caps:
            row["retry_tries"] = ",".join(str(k) for _, k, _ in rlog)
        if args.mode == "gated_home_base_map1" and map1_ctx["mrow"] is not None:
            row.update(map1_ctx["mrow"])
        if ens_fn is not None:
            row["ens_dis"] = ",".join(str(x) for x in r["ens"])
            row["ens_dis_post"] = ",".join("" if x is None else str(x) for x in r["ens_post"])
            row["ens_members"] = " ".join(Path(c).parent.name for c in args.ens)
        if r["reset"]:
            row["reset"] = ",".join(map(str, r["reset"]))
        if thr is not None:
            row["ens_thr"] = thr
        succ, ever, nst, sh, ms = r["succ"], r["ever"], r["nst"], r["sh"], r["ms"]
        if r["home"]:
            keys = ["home_steps", "home_from_cm", "home_from_deg", "home_err_cm", "home_err_deg", "home_cap",
                    "home_jfrom_rad"]
            if args.mode == "gated_home_restore":
                keys += ["restored", "restored_cm"]
            if args.mode in ORACLE_MODES:
                keys += ["nav_steps", "nav_reason", "nav_err_m", "off_goal", "off_after_nav", "off_after_home",
                         "arm_err_after_drive", "second_home", "drive_contacts", "tuck_err_cm"]
            if seen:
                keys += SEEN_KEYS
            row.update({k: ",".join(str(h.get(k, "")) for h in r["home"]) for k in keys})
            row["prev_kept"] = ",".join(map(str, r["prev_kept"]))
        row["joint_dist_rad"] = ",".join(str(m["jd"]) for m in r["meas"])
        row["fixture_off"] = ";".join(m["off"] for m in r["meas"])
        row["fixture_vis"] = ";".join(m.get("vis", "") for m in r["meas"])
        if len(succ) and not all(succ):
            row["end_nearest"] = end_nearest(env, obs, todo, len(succ) - 1)
        if args.mode in ORACLE_MODES + SEEN_MODES:
            row["instruction"] = " | ".join(s.sentence for s in steps)     # drawer side may change after the drive
        row.update(success=int(len(succ) == len(todo) and all(succ)), steps=sum(nst),
                   seconds=round(time.time() - t0, 2), model_seconds=round(ms, 2),
                   step_success=",".join(map(str, succ)), step_ever=",".join(map(str, ever)),
                   step_steps=",".join(map(str, nst)),
                   step_pointer=";".join(_STEP_POINTER["log"]),
                   shift_base_m=",".join(f"{x[0]:.3f}" for x in sh), shift_yaw_deg=",".join(f"{x[1]:.1f}" for x in sh),
                   shift_eef_m=",".join(f"{x[2]:.3f}" for x in sh), grip0=",".join(f"{x[3]:.3f}" for x in sh))
        print(json.dumps({k: row.get(k) for k in ("episode", "seed", "mode", "step_success", "step_steps",
                                                  "shift_eef_m", "seconds")}), flush=True)
        if _SLOG["logs"]:       # D82: label the first failed step (gated chains stop there)
            k = next((j for j, v in enumerate(succ) if not v), None)
            if k is not None and k < len(_SLOG["logs"]):
                tk, sl, bud = _SLOG["logs"][k]
                lab = sl.label(bud, int(nst[k]), False, handover=handover_of(r, k))
                if ever[k]:
                    lab["tags"] = (lab["tags"] + " undid_success").strip()
                row.update({f"d82_{c}": v for c, v in lab.items()}, d82_step=k + 1, d82_task=tk)
            sd = Path(args.video_dir or (Path(args.out).parent if args.out else ".")) / "state"
            sd.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sd / f"{args.chain}_seed{seed}_state.npz",
                                **{f"s{j + 1}_{c}": v for j, (_, sl, _) in enumerate(_SLOG["logs"])
                                   for c, v in sl.arrays().items()})
        if VID["frames"]:
            import imageio
            Path(args.video_dir).mkdir(parents=True, exist_ok=True)
            imageio.mimsave(Path(args.video_dir) / f"{args.chain}_seed{seed}_{'ok' if row['success'] else 'fail'}.mp4",
                            VID["frames"], fps=10)
        if w:
            w.writerow(row); f.flush()


if __name__ == "__main__":
    main()
