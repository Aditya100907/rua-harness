"""Pick / place cut for RoboCasa (T2c, orders Dec 18; LIBERO version: policy/libero/prims.py cut_pick_place).

A pick-and-place demo is cut once, at the first frame where the gripper touches the object and the object is 3 cm
above its start height:
  pick   [0, L)   text "primitive: pick",  points: the object
  place  [L, n)   text "primitive: place", points: the object at L, and the whole-task place point
Every other task keeps its whole demo and the whole-task command ("whole" segments), so against a whole-task
checkpoint trained on the same tasks and demos the cut is the only difference.

The object point is the whole-task command's grasp point (labels_center), moved by the object body's displacement for
the place piece. At test time `Commander` does the same from the simulator and hands over at the same 3 cm rule. The
hand-over and the object's position at the lift are oracle signals: say so next to every score.

    python -m policy.pickplace labels --tasks ... --labels-dir $SCR/labels_center --out $SCR/primitives_pp/labels
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LIFT_M = 0.03


def is_cut(task: str) -> bool:
    return task.startswith("PickPlace")


def lift_frame(contact: np.ndarray, pos: np.ndarray) -> int | None:
    up = np.asarray(contact, bool) & (pos[:, 2] - pos[0, 2] >= LIFT_M)
    return int(np.argmax(up)) if up.any() else None


def cut(contact: np.ndarray, pos: np.ndarray, grasp_world, place_world) -> list[dict] | None:
    n, L = len(pos), lift_frame(contact, pos)
    if L is None or L < 1 or L >= n - 1 or grasp_world is None or place_world is None:
        return None
    r = lambda p: np.round(np.asarray(p, float), 5).tolist()   # noqa: E731
    return [{"name": "pick", "start": 0, "end": L, "target_world": r(grasp_world), "goal_world": None},
            {"name": "place", "start": L, "end": n, "target_world": r(np.asarray(grasp_world) + pos[L] - pos[0]),
             "goal_world": r(place_world)}]


class Commander:
    """Feeds a pick/place checkpoint its two commands during one pick-and-place. Build it after runner.set_task
    (whole-task command in runner.cmd); call `switched()` after every simulator step: True once, at the hand-over,
    and then the caller asks the policy for a new chunk."""

    def __init__(self, env, runner, task: str):
        from policy.prim_eval import Grader
        from policy.primitives import prim_text
        self.runner, self.g, self.text = runner, Grader(env, task), prim_text
        self.full = dict(runner.cmd)
        self.p0, self.stage, self.t, self.t_lift = self.g.obj_pos(), "pick", 0, None
        self._set(self.full["grasp_world"], None)

    def _set(self, target, goal) -> None:
        self.runner.policy.set_instruction(self.text(self.stage))
        self.runner.cmd = {**self.full, "grasp_world": None if target is None else np.asarray(target, float),
                           "place_world": None if goal is None else np.asarray(goal, float),
                           "has": [target is not None, goal is not None]}

    def switched(self) -> bool:
        self.t += 1
        if self.stage == "place":
            return False
        p = self.g.obj_pos()
        if p[2] - self.p0[2] < LIFT_M or not self.g.touching():
            return False
        self.stage, self.t_lift = "place", self.t
        self._set(np.asarray(self.full["grasp_world"], float) + p - self.p0, self.full["place_world"])
        return True


def commander(env, runner, task: str) -> Commander | None:
    """A Commander when the checkpoint was trained on pick/place labels and the task is cut, else None."""
    return Commander(env, runner, task) if getattr(runner, "pickplace", False) and is_cut(task) else None


def cmd_labels(a) -> None:
    from policy.label_commands import load_labels
    from policy.primitives import traces_dir
    for task in a.tasks:
        lb = {l["episode"]: l for l in load_labels(task, Path(a.labels_dir))}
        out, fails, frac = {}, [], []
        for ep, l in sorted(lb.items()):
            if not is_cut(task):
                out[ep] = [{"name": "whole", "start": 0, "end": int(l["n_frames"])}]
                continue
            f = traces_dir() / task / f"ep_{ep:06d}.npz"
            tr = np.load(f) if f.exists() else None
            if tr is None or len(tr["target_pos"]) != int(l["n_frames"]):
                fails.append((ep, "no trace" if tr is None else "length"))
                continue
            segs = cut(tr["contact_target"], tr["target_pos"], l.get("grasp_world"), l.get("place_world"))
            if segs is None:
                fails.append((ep, "no lift or no point"))
                continue
            out[ep] = segs
            frac.append(segs[0]["end"] / segs[1]["end"])
        p = Path(a.out) / f"{task}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"task": task, "rules": "policy/pickplace.py", "episodes": out}))
        print(f"PP_LABELS {task}: {len(out)} demos, {len(fails)} failed {fails[:5]}"
              + (f", pick share of the demo median {np.median(frac):.2f}" if frac else ", whole demos"), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    b = ap.add_subparsers(dest="cmd", required=True).add_parser("labels")
    b.add_argument("--tasks", nargs="+", required=True)
    b.add_argument("--labels-dir", required=True)
    b.add_argument("--out", required=True)
    cmd_labels(ap.parse_args())


if __name__ == "__main__":
    main()
