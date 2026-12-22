"""Full system v2 on LIBERO-10 (Table 3, docs/full_system_v2.md): an LLM plans the steps, the pointer gives each
step's 3D target, the whole-task 3D policy (arm A, points_3d_dist) executes it.

    python -m policy.libero.full_system plan  --tasks 0 2 3 --scenes 5 ...      # gate 1 a
    python -m policy.libero.full_system point --pointer CKPT --tasks 0 2 3 --scenes 5   # gate 1 b
    python -m policy.libero.full_system step  --ckpt CKPT --pointer CKPT --tasks 0 2 3 --scenes 3 --video 3  # gate 1 c
    python -m policy.libero.full_system check --tasks 0 2 3              # gate 1 e
    python -m policy.libero.full_system episode --ckpt CKPT --pointer CKPT --tasks 0 2 3 --scenes 1 --video 1  # gates 2-5
    python -m policy.libero.full_system episode --policy pi05 --vla 127.0.0.1:6101 --render-size 256 ...  # 429 L2/L3
    python -m policy.libero.full_system solo --policy groot17 --vla 127.0.0.1:6101 --render-size 256 ...   # 429 L2s/L3s

--policy pi05|groot17 (research 429): the same agent, skills, step budgets and seam, but the step runs a public LIBERO
VLA (policy/libero/vla.py) given the step's libero_90 task language; no pointer. `solo` runs the VLA alone on the full
LIBERO-10 instruction (the matched control), until task success or --horizon.

Skills: the 13 libero_90 tasks arm A was trained on, named to the LLM by their instruction. A chosen skill fixes the
policy's task statistics, its command text (prims.command_text of that task's BDDL goal) and the words the pointer
gets ("grasp: <object>", "place: <target>"). The pointer sees agentview (as its "left" camera) and wrist, the
most trusted camera's pixel is lifted with that camera's live depth point map (robot base frame, metres).

A step ends on its budget (1.2 x p90 demo length of its libero_90 task, capped by the robot time left) or when the
whole LIBERO-10 task succeeds. Grading only, never shown to the LLM and never used to stop a step: the step's own
goal predicate in the LIBERO-10 env and env.check_success().
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from policy import paths
from policy.libero import prims as P
from policy.libero import sim

L10 = {0: "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
       2: "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
       3: "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it"}
SKILLS = ["KITCHEN_SCENE3_put_the_frying_pan_on_the_stove", "KITCHEN_SCENE3_put_the_moka_pot_on_the_stove",
          "KITCHEN_SCENE3_turn_on_the_stove", "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet",
          "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet",
          "KITCHEN_SCENE4_put_the_black_bowl_on_top_of_the_cabinet",
          "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet",
          "KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack",
          "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket",
          "LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket",
          "LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket",
          "LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket",
          "LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket"]
# the steps each LIBERO-10 task needs; ORDERED: the order matters (the drawer must be open while the bowl goes in)
EXPECTED = {0: {"steps": [SKILLS[8], SKILLS[12]], "ordered": False},
            2: {"steps": [SKILLS[2], SKILLS[1]], "ordered": False},
            3: {"steps": [SKILLS[4], SKILLS[3]], "ordered": True}}
STEP_MARGIN = 1.2


def skill_text(key: str) -> str:
    """'KITCHEN_SCENE3_turn_on_the_stove' -> 'turn on the stove' (what the LLM sees)."""
    return re.sub(r"^[A-Z_]+SCENE\d+_", "", key).replace("_", " ")


def plan_ok(task: int, plan: list[str]) -> bool:
    """Gate 1 a: the plan names exactly the expected skills (as instruction texts), in order where order matters."""
    want = [skill_text(k) for k in EXPECTED[task]["steps"]]
    got = [p.strip().lower().rstrip(".") for p in plan]
    if EXPECTED[task]["ordered"]:
        return got == want
    return sorted(got) == sorted(want)


def spec_from_goal(g) -> dict:
    """prims.goal_spec for one goal predicate (a LIBERO-10 goal has several)."""
    ns = SimpleNamespace(parsed_problem={"goal_state": [list(g)]})
    return P.goal_spec(ns)


def place_name(place: str) -> str:
    """BDDL place -> object words base: 'basket_1_contain_region' -> 'basket_1', 'flat_stove_1_cook_region' ->
    'flat_stove_1', 'white_cabinet_1_bottom_region' -> 'white_cabinet_1_bottom'."""
    return re.sub(r"_(contain|cook|top_side)$", "", re.sub(r"_region$", "", place))


def bddl_path(suite: str, name: str) -> str:
    from libero.libero import get_libero_path
    return os.path.join(get_libero_path("bddl_files"), suite, name + ".bddl")


_SKILL_CACHE: dict = {}


def skill_info(key: str) -> dict:
    """libero_90 task -> its goal predicate, spec, command text, pointer words, step budget."""
    if key in _SKILL_CACHE:
        return _SKILL_CACHE[key]
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from policy.libero.points import human
    g = robosuite_parse_problem(bddl_path("libero_90", key))["goal_state"][0]
    spec = spec_from_goal(g)
    place = spec["place"]
    words_place = None if place is None else human(place_name(place))
    info = {"key": "libero_90/" + key, "goal": [x.lower() for x in g], "spec": spec,
            "kv_text": P.command_text(spec), "language": libero90_language(key), "grasp_words": human(spec["target"]) if spec["pred"] in ("on", "in")
            else P.command_text(spec).split(" object ", 1)[1], "place_words": words_place,
            "budget": step_budget("libero_90/" + key)}
    _SKILL_CACHE[key] = info
    return info


def libero90_language(name: str) -> str:
    """The libero_90 task's own instruction (what a sentence policy is given for this skill)."""
    from libero.libero import benchmark
    bm = benchmark.get_benchmark_dict()["libero_90"]()
    return bm.get_task([bm.get_task(i).name for i in range(bm.n_tasks)].index(name)).language


def step_budget(task_key: str) -> int:
    import h5py
    from policy.libero.data import demo_path
    with h5py.File(demo_path(task_key), "r") as h:
        n = [h["data"][k]["actions"].shape[0] for k in sim.demo_keys(h)]
    return int(STEP_MARGIN * np.percentile(n, 90))


def step_pred(env, info: dict):
    """The LIBERO-10 goal predicate this skill achieves (matched by name; None if the task has no such goal)."""
    for g in env.env.parsed_problem["goal_state"]:
        if [x.lower() for x in g] == info["goal"]:
            return g
    return None


def pred_holds(env, g) -> bool:
    return bool(env.env._eval_predicate(g))


# ------------------------------------------------------------------ targets
def oracle_points(env, g) -> tuple[list, list | None]:
    """Grading / reference twin: the predicate's target body and BDDL place point, base frame (metres)."""
    spec = spec_from_goal(g)
    base = P.base_pose(env)
    _, main = P.target_bodies(env, spec)
    gp = P.to_base(env.env.sim.data.body_xpos[main], base)
    pl = P.place_point(env, spec)
    return gp.tolist(), (None if pl is None else P.to_base(pl, base).tolist())


def pointer_images(obs) -> dict:
    ims = sim.images(obs, ("agentview", "wrist"), size=256)
    return {"left": ims[0], "wrist": ims[1]}


def pointer_point(pointer, env, obs, words: str, role: str) -> dict:
    """Pointer pixel in the most trusted camera, lifted with that camera's live point map (base frame, metres)."""
    from policy.pointer import choose_camera
    pred = pointer.point(pointer_images(obs), words, role)
    cam = choose_camera(pred, ("left", "wrist"))
    u, v = pred[cam]["u"], pred[cam]["v"]
    pm = P.point_map(env, P.CAM_NAMES["agentview" if cam == "left" else "wrist"], P.PM_SIZE, P.base_pose(env))
    s = P.PM_SIZE / 256
    x = pm[:, min(int(v * s), P.PM_SIZE - 1), min(int(u * s), P.PM_SIZE - 1)]
    return {"cam": cam, "u": u, "v": v, "peak": pred[cam]["peak"], "vis": pred[cam]["vis"],
            "xyz": None if not np.isfinite(x).all() else [float(t) for t in x]}


def step_targets(pointer, env, obs, info: dict) -> dict:
    g = pointer_point(pointer, env, obs, info["grasp_words"], "grasp")
    p = None if info["place_words"] is None else pointer_point(pointer, env, obs, info["place_words"], "place")
    return {"grasp": g, "place": p}


def err_cm(a, b) -> float | None:
    if a is None or b is None:
        return None
    return round(100 * float(np.linalg.norm(np.asarray(a) - np.asarray(b))), 1)


# ------------------------------------------------------------------ env and policy
def make(task: int, size: int = sim.RAW_SIZE):
    env = sim.make_env(bddl_path("libero_10", L10[task]), size=size)
    from libero.libero import benchmark
    bm = benchmark.get_benchmark_dict()["libero_10"]()
    tid = [bm.get_task(i).name for i in range(bm.n_tasks)].index(L10[task])
    t = bm.get_task(tid)
    return env, sim.init_states(t), t.language


def reset(env, states, i: int):
    obs = sim.reset_to_state(env, states[i % len(states)])
    for _ in range(sim.WAIT_STEPS):
        obs, _, _, _ = env.step(sim.NOOP)
    return obs


def run_step(env, runner, obs, info: dict, grasp, place, budget: int, frames=None, execute: int = 8):
    """One skill with the given base-frame points; stops on its budget or the whole task's success."""
    runner.env = env
    runner.set_task(info["key"], info["language"] if getattr(runner, "sentence", False) else info["kv_text"])
    runner.set_points(info["kv_text"], grasp, place)
    t = 0
    while t < budget:
        chunk = runner.act(obs)
        for a in np.asarray(chunk, np.float64)[:execute]:
            a = a.copy()
            a[6] = 1.0 if a[6] > 0 else -1.0
            obs, _, _, _ = env.step(np.clip(a, -1, 1))
            t += 1
            if frames is not None:
                frames.append(np.concatenate(list(sim.images(obs, size=None)), axis=1))
            if env.check_success() or t >= budget:
                return obs, t
    return obs, t


HOME_TOL, HOME_MAX = 0.02, 80     # seam: within 2 cm of the start pose (Adi's gate 1 d bar), at most 4 s of robot time


def _robot_contacts(env) -> int:
    """Contacts between the robot (arm or gripper) and anything else, at this instant."""
    e = env.env
    m, d = e.sim.model, e.sim.data
    rob = lambda g: m.body(m.geom_bodyid[g]).name.startswith(("robot0_", "gripper0_"))
    return sum(1 for c in d.contact[:d.ncon] if rob(c.geom1) != rob(c.geom2))


def go_home(env, obs, home: tuple, frames=None, max_steps: int = HOME_MAX):
    """Seam between steps (LIBERO): open the gripper, rise to the start pose's height, then move to the start pose
    (position and orientation), with OSC delta actions. The start pose is the robot's own proprioception at reset,
    where every training demo of the policy begins. Returns obs, steps used, final error (cm), steps in contact."""
    from robosuite.utils import transform_utils as T
    hp, hq = home
    used, touch = 0, 0
    while used < max_steps:
        p = np.asarray(obs["robot0_eef_pos"], np.float64)
        q = np.asarray(obs["robot0_eef_quat"], np.float64)
        if np.linalg.norm(p - hp) < HOME_TOL:
            break
        goal = hp.copy()
        if p[2] < hp[2] - 0.02 and np.linalg.norm(p[:2] - hp[:2]) > 0.03:   # rise first, then move across
            goal = np.r_[p[:2], hp[2]]
        dr = T.quat2axisangle(T.mat2quat(T.quat2mat(hq) @ T.quat2mat(q).T))
        a = np.zeros(7)
        a[:3] = np.clip((goal - p) / 0.05, -1, 1)
        a[3:6] = np.clip(dr / 0.5, -1, 1)
        a[6] = -1.0
        obs, _, _, _ = env.step(a)
        used += 1
        touch += int(_robot_contacts(env) > 0)
        if frames is not None:
            frames.append(np.concatenate(list(sim.images(obs, size=None)), axis=1))
    err = 100 * float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"], np.float64) - hp))
    return obs, used, round(err, 1), touch


OPEN_MAX, BACK_M, BACK_MAX = 15, 0.06, 20   # home_backoff seam (Adi, Dec 4): open fully, back straight off 6 cm, then home


def go_home_backoff(env, obs, home: tuple, frames=None, max_steps: int = HOME_MAX):
    """Moka seam fix (Adi, Dec 4). Seam in three phases, each with zero rotation until the last:
    1. open: hold the hand still and open the gripper until the fingers stop moving (at most OPEN_MAX steps);
    2. back off: move straight back along the gripper's approach axis (eef frame z) by BACK_M, no rotation;
    3. home: go_home (rise first, then move across and rotate to the start pose).
    Returns obs, steps used, final error (cm), steps in contact (all phases)."""
    from robosuite.utils import transform_utils as T
    used, touch = 0, 0

    def step(a):
        nonlocal obs, used, touch
        obs, _, _, _ = env.step(a)
        used += 1
        touch += int(_robot_contacts(env) > 0)
        if frames is not None:
            frames.append(np.concatenate(list(sim.images(obs, size=None)), axis=1))

    prev = None
    while used < min(OPEN_MAX, max_steps):
        a = np.zeros(7)
        a[6] = -1.0
        step(a)
        w = float(np.sum(np.abs(np.asarray(obs["robot0_gripper_qpos"], np.float64))))
        if prev is not None and abs(w - prev) < 1e-4:
            break
        prev = w
    p0 = np.asarray(obs["robot0_eef_pos"], np.float64).copy()
    back = -T.quat2mat(np.asarray(obs["robot0_eef_quat"], np.float64))[:, 2]   # opposite the approach direction
    goal = p0 + BACK_M * back
    n0 = used
    print("SEAM_BACKOFF", json.dumps({"open_steps": used, "width": round(float(np.sum(np.abs(obs["robot0_gripper_qpos"]))), 4),
                                      "back_dir": np.round(back, 3).tolist()}), flush=True)
    while used < max_steps and used - n0 < BACK_MAX:
        p = np.asarray(obs["robot0_eef_pos"], np.float64)
        if np.linalg.norm(goal - p) < 0.01:
            break
        a = np.zeros(7)
        a[:3] = np.clip((goal - p) / 0.05, -1, 1)
        a[6] = -1.0
        step(a)
    obs, hu, err, ht = go_home(env, obs, home, frames, max(0, max_steps - used))
    return obs, used + hu, err, touch + ht


def save_final(env, d: Path, size: int) -> None:
    """Final front and wrist images at `size` px (the agent sees 128) and the flattened sim state, for
    policy.libero.done_check --full-res."""
    import imageio
    rs = env.env
    for cam in ("agentview", "robot0_eye_in_hand"):
        im = np.asarray(rs.sim.render(camera_name=cam, width=size, height=size))[::-1]
        imageio.imwrite(d / f"final_{cam}_{size}.png", im)
    np.save(d / "final_state.npy", np.asarray(rs.sim.get_state().flatten()))


def save_video(frames, path: Path) -> None:
    if frames:
        import imageio.v3 as iio
        path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(path, np.stack(frames[::2]), fps=10)


# ------------------------------------------------------------------ LLM
SYSTEM = """You control a robot arm in a simulated room by calling skills. Each skill is a short task the robot was
trained on; it runs to its end and then you get new camera images. Skills you can call (use the exact text):
{skills}
Reply with one JSON object only:
{{"thought": "<short>", "plan": ["<skill>", ...], "action": "run_skill" or "done", "skill": "<skill>"}}
"plan" lists the skills still needed to finish the instruction, in order, starting with the one you call now.
"skill" is the skill to call now (the first item of plan). Use "action": "done" when the instruction is finished
(or cannot be finished), with an empty plan. Call only skills that the instruction needs."""


def chat_from_args(a, log_path: Path):
    from policy.commander.open_model import Chat, server_url
    return Chat(url=server_url(a.url), model=a.model, max_tokens=a.max_tokens, timeout=600, log_path=log_path,
                api_key=os.environ.get(a.api_key_env, "") if a.api_key_env else "", json_schema=None,
                extra={}, retries=a.retries, retry_budget_s=a.retry_budget)


def images_msg(obs, text: str, size: int = 256) -> dict:
    from policy.commander.open_model import png_b64
    ims = sim.images(obs, ("agentview", "wrist"), size=256)
    parts = [{"type": "text", "text": text}]
    for name, im in zip(("front camera", "wrist camera"), ims):
        parts.append({"type": "text", "text": name + ":"})
        parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(im, size)}})
    return {"role": "user", "content": parts}


def ask(chat, messages: list) -> dict:
    from policy.commander.open_model import parse_json
    reply = chat(messages)
    messages.append({"role": "assistant", "content": reply})
    d = parse_json(reply) or {}
    return d if isinstance(d, dict) else {}


def skill_by_text(text: str) -> str | None:
    t = (text or "").strip().lower().rstrip(".")
    for k in SKILLS:
        if skill_text(k) == t:
            return k
    return None


def system_msg() -> dict:
    return {"role": "system", "content": SYSTEM.format(skills="\n".join("- " + skill_text(k) for k in SKILLS))}


# ------------------------------------------------------------------ gate 1 pieces
def cmd_plan(a) -> None:
    out = open_out(a, ["task", "scene", "ok", "plan", "skill", "action", "seconds", "prompt_tokens",
                       "completion_tokens"])
    for task in a.tasks:
        env, states, lang = make(task)
        for i in range(a.start, a.start + a.scenes):
            obs = reset(env, states, i)
            d = Path(a.epdir) / f"plan_t{task}_s{i}"
            d.mkdir(parents=True, exist_ok=True)
            chat = chat_from_args(a, d / "calls.jsonl")
            msgs = [system_msg(), images_msg(obs, f"Instruction: {lang}")]
            r = ask(chat, msgs)
            plan = r.get("plan") or []
            ok = plan_ok(task, plan) if isinstance(plan, list) else False
            row = dict(task=task, scene=i, ok=int(ok), plan=json.dumps(plan), skill=r.get("skill"),
                       action=r.get("action"), seconds=round(chat.seconds, 1), prompt_tokens=chat.prompt_tokens,
                       completion_tokens=chat.completion_tokens)
            out.writerow(row)
            print("PLAN", row, flush=True)
        env.close()


def cmd_point(a) -> None:
    from policy.pointer import Pointer
    pointer = Pointer(a.pointer, device="cpu")
    out = open_out(a, ["task", "scene", "skill", "role", "cam", "u", "v", "peak", "vis", "xyz", "oracle", "err_cm"])
    for task in a.tasks:
        env, states, _ = make(task)
        for i in range(a.start, a.start + a.scenes):
            obs = reset(env, states, i)
            for k in EXPECTED[task]["steps"]:
                info = skill_info(k)
                g = step_pred(env, info)
                og, op = oracle_points(env, g)
                tg = step_targets(pointer, env, obs, info)
                for role, pr, orc in (("grasp", tg["grasp"], og), ("place", tg["place"], op)):
                    if pr is None:
                        continue
                    row = dict(task=task, scene=i, skill=skill_text(k), role=role, cam=pr["cam"],
                               u=round(pr["u"], 1), v=round(pr["v"], 1), peak=round(pr["peak"], 3),
                               vis=round(pr["vis"], 3), xyz=json.dumps(pr["xyz"]), oracle=json.dumps(orc),
                               err_cm=err_cm(pr["xyz"], orc))
                    out.writerow(row)
                    print("POINT", row, flush=True)
            if a.save_images:
                import imageio.v3 as iio
                ims = pointer_images(obs)
                Path(a.epdir).mkdir(parents=True, exist_ok=True)
                iio.imwrite(Path(a.epdir) / f"point_t{task}_s{i}.png", np.concatenate([ims["left"], ims["wrist"]], 1))
        env.close()


def cmd_step(a) -> None:
    """Gate 1 c: the first expected step of each task, alone, with the pointer's target (and --oracle-targets twin)."""
    from policy.libero.eval import LiberoPolicyRunner
    from policy.pointer import Pointer
    runner = LiberoPolicyRunner(a.ckpt, device="cpu")
    pointer = None if a.oracle_targets else Pointer(a.pointer, device="cpu")
    out = open_out(a, ["task", "scene", "skill", "targets", "step_ok", "task_success", "steps", "budget",
                       "grasp_err_cm", "place_err_cm", "seconds"])
    for task in a.tasks:
        env, states, _ = make(task)
        k = EXPECTED[task]["steps"][a.step_index]
        info = skill_info(k)
        for i in range(a.start, a.start + a.scenes):
            t0 = time.time()
            obs = reset(env, states, i)
            g = step_pred(env, info)
            og, op = oracle_points(env, g)
            if pointer is None:
                gp, pp = og, op
            else:
                tg = step_targets(pointer, env, obs, info)
                gp, pp = tg["grasp"]["xyz"], (None if tg["place"] is None else tg["place"]["xyz"])
            frames = [] if i - a.start < a.video else None
            obs, used = run_step(env, runner, obs, info, gp, pp, info["budget"], frames)
            ok = pred_holds(env, g)
            save_video(frames, Path(a.epdir) / f"step_t{task}_s{i}_{'ok' if ok else 'fail'}.mp4")
            row = dict(task=task, scene=i, skill=skill_text(k), targets="oracle" if pointer is None else "pointer",
                       step_ok=int(ok), task_success=int(env.check_success()), steps=used, budget=info["budget"],
                       grasp_err_cm=err_cm(gp, og), place_err_cm=err_cm(pp, op), seconds=round(time.time() - t0, 1))
            out.writerow(row)
            print("STEP", row, flush=True)
        env.close()


def cmd_check(a) -> None:
    """Gate 1 e: the grader on demo replays (should pass every step and the task) and on obvious failures (the arm
    does nothing for the task's horizon; should fail)."""
    import h5py
    from policy.libero.data import demo_path
    import imageio.v3 as iio
    out = open_out(a, ["task", "case", "steps_true", "task_true", "ever_true", "expected", "correct"])
    Path(a.epdir).mkdir(parents=True, exist_ok=True)
    for task in a.tasks:
        env, states, _ = make(task)
        preds = [step_pred(env, skill_info(k)) for k in EXPECTED[task]["steps"]]
        with h5py.File(demo_path("libero_10/" + L10[task]), "r") as h:
            keys = sim.demo_keys(h)
            for j in range(a.demos):
                d = h["data"][keys[j]]
                sim.reset_to_demo(env, d)
                ever = False
                for act in np.asarray(d["actions"]):
                    obs, _, _, _ = env.step(act)
                    ever = ever or bool(env.check_success())
                st = [pred_holds(env, g) for g in preds]
                ts = bool(env.check_success())
                ok = all(st) and ts
                iio.imwrite(Path(a.epdir) / f"check_t{task}_demo{j}.png", np.concatenate(list(sim.images(obs, size=None)), 1))
                out.writerow(dict(task=task, case=f"demo{j}", steps_true=json.dumps(st), task_true=int(ts),
                                  ever_true=int(ever), expected="success", correct=int(ok)))
                print("CHECK", task, f"demo{j}", st, ts, "correct" if ok else "WRONG", flush=True)
        for j in range(a.fails):
            reset(env, states, j)
            ever = False
            for _ in range(sim.MAX_STEPS["libero_10"]):
                env.step(sim.NOOP)
                ever = ever or bool(env.check_success())
            st = [pred_holds(env, g) for g in preds]
            ts = bool(env.check_success())
            ok = not any(st) and not ts and not ever
            out.writerow(dict(task=task, case=f"noop{j}", steps_true=json.dumps(st), task_true=int(ts),
                              ever_true=int(ever), expected="failure", correct=int(ok)))
            print("CHECK", task, f"noop{j}", st, ts, "correct" if ok else "WRONG", flush=True)
        env.close()


# ------------------------------------------------------------------ full episode (gates 2-5)
def make_runner(a):
    """Ours (arm A checkpoint) or a public VLA through its server (research 429)."""
    if a.policy == "ours":
        from policy.libero.eval import LiberoPolicyRunner
        return LiberoPolicyRunner(a.ckpt, device="cpu")
    from policy.libero.vla import VLARunner
    r = VLARunner(a.vla, a.policy)
    print("VLA", a.policy, r.info, "execute", a.execute, "render", a.render_size, flush=True)
    return r


def execute_n(a) -> int:
    if a.execute:
        return a.execute
    from policy.libero.vla import EXECUTE
    return EXECUTE.get(a.policy, 8)


def cmd_solo(a) -> None:
    """Matched control (429 L2s/L3s): the VLA alone on the full LIBERO-10 instruction, no agent, no seams, until the
    task succeeds or --horizon steps."""
    runner = make_runner(a)
    out = open_out(a, ["task", "scene", "success", "success_step", "steps", "robot_seconds", "seconds", "steps_true", "policy",
                       "execute", "horizon", "instruction"])
    H = a.horizon or sim.MAX_STEPS["libero_10"]
    for task in a.tasks:
        env, states, lang = make(task, a.render_size)
        preds = [step_pred(env, skill_info(k)) for k in EXPECTED[task]["steps"]]
        for i in range(a.start, a.start + a.scenes):
            t0 = time.time()
            d = Path(a.epdir) / f"solo_t{task}_s{i}"
            d.mkdir(parents=True, exist_ok=True)
            obs = reset(env, states, i)
            runner.seed, runner.calls = 1000 * task + i, 0
            frames = [] if i - a.start < a.video else None
            info = {"key": "libero_10/" + L10[task], "kv_text": lang, "language": lang}
            obs, t = run_step(env, runner, obs, info, None, None, H, frames, execute_n(a))
            succ = int(env.check_success())
            save_video(frames, d / f"video_{'ok' if succ else 'fail'}.mp4")
            row = dict(task=task, scene=i, success=succ, success_step=t if succ else "", steps=t,
                       robot_seconds=round(t / 20, 1),
                       seconds=round(time.time() - t0, 1), steps_true=json.dumps([pred_holds(env, g) for g in preds]),
                       policy=a.policy, execute=execute_n(a), horizon=H, instruction=lang)
            out.writerow(row)
            print("SOLO", row, flush=True)
        env.close()


def cmd_episode(a) -> None:
    from policy.pointer import Pointer
    runner = make_runner(a)
    vla = a.policy != "ours"
    pointer = None if (a.oracle_targets or vla) else Pointer(a.pointer, device="cpu")
    out = open_out(a, ["task", "scene", "success", "success_step", "steps", "robot_seconds", "seconds", "llm_calls",
                       "llm_seconds",
                       "prompt_tokens", "completion_tokens", "n_skill", "skills", "steps_true", "end_reason", "agent_claimed_success",
                       "false_success", "targets", "policy", "execute"])
    H = a.horizon or sim.MAX_STEPS["libero_10"]
    for task in a.tasks:
        env, states, lang = make(task, a.render_size)
        preds = [step_pred(env, skill_info(k)) for k in EXPECTED[task]["steps"]]
        for i in range(a.start, a.start + a.scenes):
            t0 = time.time()
            d = Path(a.epdir) / f"ep_t{task}_s{i}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "calls.jsonl").unlink(missing_ok=True)
            (d / "steps.jsonl").unlink(missing_ok=True)
            chat = chat_from_args(a, d / "calls.jsonl")
            obs = reset(env, states, i)
            if vla:
                runner.seed, runner.calls = 1000 * task + i, 0
            home = (np.asarray(obs["robot0_eef_pos"], np.float64).copy(), np.asarray(obs["robot0_eef_quat"], np.float64).copy())
            frames = [] if i - a.start < a.video else None
            msgs = [system_msg(), images_msg(obs, f"Instruction: {lang}")]
            t, skills, end = 0, [], "max_calls"
            for call in range(a.max_calls):
                r = ask(chat, msgs)
                if r.get("action") == "done":
                    end = "llm_done"
                    break
                k = skill_by_text(r.get("skill", ""))
                if k is None:
                    msgs.append({"role": "user", "content": "That is not one of the skills. Use the exact text."})
                    continue
                info = skill_info(k)
                g = step_pred(env, info)
                og, op = (None, None) if g is None else oracle_points(env, g)
                if vla:                 # the VLA gets the sentence only; simulator points are logged for grading
                    gp, pp, tg = og, op, None
                elif pointer is None and g is not None:
                    gp, pp, tg = og, op, None
                elif pointer is None:
                    gp, pp, tg = None, None, None
                else:
                    tg = step_targets(pointer, env, obs, info)
                    gp, pp = tg["grasp"]["xyz"], (None if tg["place"] is None else tg["place"]["xyz"])
                if gp is None and not vla:
                    rec = {"call": chat.n, "skill": skill_text(k), "skipped": "no grasp point"}
                    msgs.append(images_msg(obs, "The skill could not run (no target found). Choose again."))
                else:
                    seam = None
                    if a.seam in ("home", "home_backoff") and skills and t < H:
                        hf = go_home if a.seam == "home" else go_home_backoff
                        hm = HOME_MAX if a.seam == "home" else HOME_MAX + OPEN_MAX + BACK_MAX
                        obs, hu, herr, htouch = hf(env, obs, home, frames, min(hm, H - t))
                        t += hu
                        seam = {"steps": hu, "err_cm": herr, "contact_steps": htouch}
                    budget = min(info["budget"], H - t)
                    obs, used = run_step(env, runner, obs, info, gp, pp, budget, frames, execute_n(a))
                    t += used
                    rec = {"call": chat.n, "skill": skill_text(k), "used": used, "budget": budget,
                           "grasp": gp, "place": pp, "oracle_grasp": og, "oracle_place": op,
                           "grasp_err_cm": err_cm(gp, og), "place_err_cm": err_cm(pp, op),
                           "pointer": tg, "step_pred": None if g is None else bool(pred_holds(env, g)),
                           "task_success": bool(env.check_success()), "t": t, "seam": seam}
                    skills.append(skill_text(k))
                    msgs.append(images_msg(obs, f"The skill '{skill_text(k)}' finished. New images."))
                with open(d / "steps.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if env.check_success():
                    end = "task_success"
                    break
                if t >= H:
                    end = "horizon"
                    break
            succ = int(env.check_success())
            save_video(frames, d / f"video_{'ok' if succ else 'fail'}.mp4")
            if a.final_size:      # done-check at full resolution: the final scene, both cameras, plus the sim state
                save_final(env, d, a.final_size)
            row = dict(task=task, scene=i, success=succ, success_step=t if succ else "", steps=t,
                       robot_seconds=round(t / 20, 1), seconds=round(time.time() - t0, 1), llm_calls=chat.n, llm_seconds=round(chat.seconds, 1),
                       prompt_tokens=chat.prompt_tokens, completion_tokens=chat.completion_tokens,
                       n_skill=len(skills), skills=json.dumps(skills),
                       steps_true=json.dumps([pred_holds(env, g) for g in preds]), end_reason=end,
                       agent_claimed_success=int(end == "llm_done"), false_success=int(end == "llm_done" and not succ),
                       targets="none" if vla else ("oracle" if pointer is None else "pointer"), policy=a.policy,
                       execute=execute_n(a))
            out.writerow(row)
            print("EPISODE", row, flush=True)
        env.close()


# ------------------------------------------------------------------ cli
def open_out(a, cols):
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    f = open(path, "a", newline="", buffering=1)
    w = csv.DictWriter(f, fieldnames=cols + ["code_commit", "note"], extrasaction="ignore")
    if new:
        w.writeheader()
    commit = paths.code_commit()

    class W:
        def writerow(self, row):
            w.writerow({**row, "code_commit": commit, "note": a.note})
            f.flush()
    return W()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "point", "step", "check", "episode", "solo"))
    ap.add_argument("--tasks", type=int, nargs="+", default=sorted(L10))
    ap.add_argument("--scenes", type=int, default=5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--pointer", default="")
    ap.add_argument("--oracle-targets", action="store_true", help="simulator targets instead of the pointer")
    ap.add_argument("--step-index", type=int, default=0)
    ap.add_argument("--video", type=int, default=0)
    ap.add_argument("--demos", type=int, default=2)
    ap.add_argument("--fails", type=int, default=2)
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--final-size", type=int, default=0, help="episode: save the final front/wrist images at this size "
                    "and the sim state (done-check at full resolution); 0 = off")
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--policy", choices=("ours", "pi05", "groot17"), default="ours",
                    help="episode/solo: the step policy; pi05/groot17 = public LIBERO VLA via --vla (research 429)")
    ap.add_argument("--vla", default="127.0.0.1:6101", help="VLA server address (policy/libero/vla.py serve)")
    ap.add_argument("--execute", type=int, default=0,
                    help="actions executed per chunk; 0 = 8 for ours, the checkpoint's own eval setting for a VLA")
    ap.add_argument("--render-size", type=int, default=sim.RAW_SIZE,
                    help="env render size; the VLAs were trained on 256 px renders (ours: 128)")
    ap.add_argument("--horizon", type=int, default=0, help="robot steps per episode; 0 = LIBERO-10's 520. Research 429 (Dec 21 22:58): every scored row "
                         "(L1-L3, L2s, L3s) uses 720; success_step gives the 520 cut as a secondary column")
    ap.add_argument("--seam", choices=("home", "home_backoff", "none"), default="home",
                    help="between steps: return to the start pose (home), the same after opening fully and backing "
                         "straight off 6 cm (home_backoff, Adi Dec 4 moka seam fix), or start where the last step ended")
    ap.add_argument("--url", default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--model", default="Qwen3.8-Flash-Next")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--retries", type=int, default=50)
    ap.add_argument("--retry-budget", type=float, default=600.0)
    ap.add_argument("--epdir", default="runs/full_system_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    {"plan": cmd_plan, "point": cmd_point, "step": cmd_step, "check": cmd_check, "episode": cmd_episode,
     "solo": cmd_solo}[a.cmd](a)


if __name__ == "__main__":
    main()
