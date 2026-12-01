"""points_2d commands for LIBERO: which object to pick, where to put it, and where they are in the image.

The command is the RoboCasa points_2d format: the kv_text sentence ("skill pick place object <obj> to
<target>", rua_harness.command.to_policy_text style) plus a grasp mark (green) and a place mark (red) drawn on
the agentview image (policy.variants.draw_points, radius 4, the fsc_points_2d drawing). The wrist image
gets no marks, as in RoboCasa's points_2d.

Referents come from the task's BDDL goal, e.g. (On akita_black_bowl_1 plate_1) or
(In alphabet_soup_1 basket_1_contain_region): the first argument is the grasp object, the second the
place target (a region is replaced by the object it belongs to). Points are the world positions of
those bodies in the scene's start state (demo state 0 for training, after the settle steps for evaluation),
projected into the agentview camera. The agentview camera is fixed in the world, so the marks stay put
through an episode, like RoboCasa's labels (the world point at the start).

libero_spatial is the interesting suite: every scene has two identical black bowls, so the object name
alone is ambiguous; the sentence format disambiguates with spatial words, points_2d with the mark.

Camera math as simlib.camera (OpenCV axes, top-row-first, pixel centres at +0.5), copied here because
importing simlib pulls in RoboCasa, which the libero env does not have.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

CAM = "agentview"
MUJOCO_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def human(name: str) -> str:
    """BDDL object name -> words: 'akita_black_bowl_1' -> 'akita black bowl'."""
    name = re.sub(r"_(contain|top|middle|bottom|front|back|left|right)?_?region$", "", name)
    name = re.sub(r"_\d+$", "", name)
    return name.replace("_", " ")


def kv_text(grasp: str, place: str | None) -> str:
    parts = ["skill", "pick place", "object", human(grasp)]
    if place:
        parts += ["to", human(place)]
    return " ".join(parts)


def referents(env) -> tuple[str, str | None]:
    """(grasp object, place target) names from the BDDL goal of a LIBERO env."""
    e = getattr(env, "env", env)
    goal = e.parsed_problem["goal_state"]
    for g in goal:
        if len(g) == 3 and g[0].lower() in ("on", "in"):
            return g[1], g[2]
    raise ValueError(f"no On/In goal in {goal}")


def body_name(env, name: str) -> str:
    """A BDDL name -> the object it refers to (a region -> its parent object)."""
    e = getattr(env, "env", env)
    if name in e.obj_body_id:
        return name
    for obj in sorted(e.obj_body_id, key=len, reverse=True):     # 'basket_1_contain_region' -> 'basket_1'
        if name.startswith(obj + "_"):
            return obj
    raise KeyError(f"{name} is not an object of this scene ({sorted(e.obj_body_id)})")


def positions(env, grasp: str, place: str | None) -> tuple[np.ndarray, np.ndarray | None]:
    e = getattr(env, "env", env)
    pos = lambda n: np.array(e.sim.data.body_xpos[e.obj_body_id[body_name(env, n)]], dtype=np.float64)
    return pos(grasp), (pos(place) if place else None)


def camera(env, size: int = 256, cam: str = CAM) -> tuple[np.ndarray, np.ndarray]:
    """(K at size x size, T_world_cam in OpenCV axes) of a LIBERO camera at the current state."""
    sim = getattr(env, "env", env).sim
    i = sim.model.camera_name2id(cam)
    f = 0.5 * size / np.tan(np.deg2rad(sim.model.cam_fovy[i]) / 2)
    K = np.array([[f, 0.0, size / 2], [0.0, f, size / 2], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = np.asarray(sim.data.cam_xmat[i]).reshape(3, 3) @ MUJOCO_TO_OPENCV
    T[:3, 3] = sim.data.cam_xpos[i]
    return K, T


def world_to_pixel(p, K: np.ndarray, T: np.ndarray) -> tuple[float, float, float]:
    """World point -> (u, v, z): pixel-index column and row (top-row-first) and depth."""
    c = np.linalg.inv(T) @ np.r_[np.asarray(p, dtype=np.float64), 1.0]
    return (float(K[0, 0] * c[0] / c[2] + K[0, 2] - 0.5), float(K[1, 1] * c[1] / c[2] + K[1, 2] - 0.5),
            float(c[2]))


def command(env, size: int = 256) -> dict:
    """The points_2d command for the env's current state: names, world points, agentview pixels, text."""
    g, p = referents(env)
    gw, pw = positions(env, g, p)
    K, T = camera(env, size)
    return {"grasp": g, "place": p, "grasp_world": gw.tolist(), "place_world": None if pw is None else pw.tolist(),
            "uv": [list(world_to_pixel(gw, K, T)), None if pw is None else list(world_to_pixel(pw, K, T))],
            "kv_text": kv_text(g, p), "size": size}


def mark(img: np.ndarray, cmd: dict, r: int = 4) -> np.ndarray:
    """Draw the command's grasp and place marks on an upright agentview image of cmd['size'] pixels."""
    from policy.variants import draw_points
    assert img.shape[0] == cmd["size"], (img.shape, cmd["size"])
    return draw_points(img, [tuple(u) if u is not None else None for u in cmd["uv"]], r=r)


def labels_path(suite: str, root: Path | None = None) -> Path:
    import os
    base = Path(root or os.environ.get("LIBERO_LABELS", "/nfs/roberts/scratch/pi_dr877/ak3288/labels_libero"))
    return base / f"{suite}.json"


def load_labels(tasks: list[str], root: Path | None = None) -> dict:
    """{'<suite>/<task_name>': {episode: command}} for the given task keys."""
    out, cache = {}, {}
    for t in tasks:
        suite = t.split("/")[0]
        if suite not in cache:
            p = labels_path(suite, root)
            if not p.exists():
                raise FileNotFoundError(f"no LIBERO points labels at {p}; run policy.libero.label_points first")
            cache[suite] = json.loads(p.read_text())
        if t not in cache[suite]:
            raise KeyError(f"{t} missing from {labels_path(suite, root)}")
        out[t] = {int(k): v for k, v in cache[suite][t].items()}
    return out
