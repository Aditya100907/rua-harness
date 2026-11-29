"""The policy service: our trained checkpoint behind a Unix socket, for HexaShell's simulator server.

HexaShell's RoboCasa server runs in its own Python 3.12 venv, which has no torch and no DEM. Our policy
runs here, in the `dem` env, and the server asks it for actions (policy/hexashell_tool/casa.py is the
client; policy/hexashell_tool/wire.py the message format).

    python -m policy.hexashell_tool.service --ckpt CKPT --socket /tmp/rua_policy.sock [--device cpu]

Requests (one connection at a time; a client may send many):

* {"op": "info"} -> format, cams, tasks, checkpoint, image size.
* {"op": "begin", "task", "skill", "object", "target", "source", "direction", "instruction",
  "grasp_world", "place_world"} -> checks the fields (rua_harness.command), builds the words the policy
  reads and sets the task's normalization. Returns {"words", "format", "notes"}.
* {"op": "act", "images": uint8 [K, 256, 256, 3] in `cams` order, dataset orientation (top row first),
  "state": [16] (policy.sim.state16)} -> {"chunk": [16, 12] raw LeRobot-order actions}.

Errors come back as {"ok": False, "kind": "ValueError" | "RobotError", "error": text}.
"""
from __future__ import annotations

import argparse
import os
import socket
import time
import traceback
from pathlib import Path

import numpy as np

from policy import paths, sim
from policy.hexashell_tool import wire

#: formats this service can run from images, state and world points alone
WORD_FORMATS = ("sentence", "sentence_spatial", "kv_text")
POINT_FORMATS = ("points_3d_rgb", "points_2d")


class Refuse(Exception):
    def __init__(self, kind: str, text: str):
        super().__init__(text)
        self.kind, self.text = kind, text


def stats_task(stats: dict, task: str) -> str:
    """The task whose normalization a checkpoint uses for `task` (as PolicyRunner.set_task)."""
    if task in stats["per_task"]:
        return task
    src = paths.source_task(task)
    if src in stats["per_task"]:
        return src
    twins = [t for t, s in paths.VIRTUAL_TASKS.items() if s == task and t in stats["per_task"]]
    if twins:
        return twins[0]
    raise Refuse("RobotError", f"run_skill: the skill model was not trained on the task {task}")


def obs_from(images: np.ndarray, state: np.ndarray, cams) -> dict:
    """The obs dict PolicyRunner.act reads, from dataset-orientation images and the 16-number state."""
    obs = {f"{sim.CAMERAS[c]}_image": np.ascontiguousarray(np.asarray(images[k], np.uint8)[::-1])
           for k, c in enumerate(cams)}
    s, i = np.asarray(state, np.float64).reshape(-1), 0
    for key, n in sim.STATE_KEYS:
        obs[key] = s[i:i + n]
        i += n
    return obs


class Service:
    def __init__(self, ckpt: str, device: str):
        from policy.eval import PolicyRunner
        self.ckpt = str(ckpt)
        self.runner = PolicyRunner(self.ckpt, device=device)
        self.format = self.runner.format
        self.calls = 0

    def info(self) -> dict:
        r = self.runner
        st = Path(self.ckpt).stem
        return {"format": self.format, "cams": list(r.cams), "size": 256, "checkpoint": self.ckpt,
                "run_id": Path(self.ckpt).parent.name,
                "step": int(st.split("_")[-1]) if st.startswith("ckpt_") else None,
                "tasks": sorted(r.stats["per_task"]), "objective": r.objective, "nfe": r.nfe, "z0": r.z0}

    def begin(self, task, skill, object=None, target=None, source=None, direction=None, instruction=None,
              grasp_world=None, place_world=None, canonicalize=False, categories=None) -> dict:
        from rua_harness.command import Command, Ref, to_policy_text, to_sentence, validate
        from policy.data import task_quantiles
        from policy.hexashell_tool.tool import build_command
        r, fmt = self.runner, self.format
        if fmt not in WORD_FORMATS + POINT_FORMATS:
            raise Refuse("RobotError", f"run_skill: this skill model (format {fmt}) cannot run as a tool")
        if fmt == "points_2d" and r.cfg.get("mark_all_cams"):
            raise Refuse("RobotError", "run_skill: this skill model (points_2d, marks on all cameras) cannot run as a tool")
        cmd = Command(skill=str(skill), object=Ref(object) if object else None, target=Ref(target) if target else None,
                      source=source, direction=direction)
        try:
            validate(cmd)
        except ValueError as exc:
            raise Refuse("ValueError", f"run_skill: {exc}") from None
        if canonicalize:          # agent-wording fix (b), policy/hexashell_tool/canon.py
            from policy.hexashell_tool.canon import canonicalize_command
            cmd = canonicalize_command(cmd, str(task), categories)
        notes = []
        r.quant = task_quantiles(r.stats, stats_task(r.stats, str(task)))
        r.env = None
        if fmt in ("sentence", "sentence_spatial"):
            words = str(instruction).strip() if instruction else to_sentence(cmd)
            r.cmd = None
            if grasp_world is not None or place_world is not None:
                notes.append("this skill model reads words only: the points were not used")
        else:
            gw = None if grasp_world is None else np.asarray(grasp_world, np.float64).reshape(3)
            pw = None if place_world is None else np.asarray(place_world, np.float64).reshape(3)
            r.cmd = build_command(cmd, gw, pw)
            words = r.cmd["kv_text"]
            if instruction:
                notes.append("this skill model reads the fields, not a sentence: the instruction was not used")
            if fmt in POINT_FORMATS:
                for role, p in (("object", gw), ("target", pw)):
                    if getattr(cmd, role) is not None and p is None:
                        notes.append(f"no point for the {role}: the skill runs without it")
            elif gw is not None or pw is not None:
                notes.append("this skill model reads words only: the points were not used")
        r.policy.set_instruction(words)
        return {"words": words, "format": fmt, "notes": notes}

    def act(self, images, state) -> dict:
        if self.runner.quant is None:
            raise Refuse("RobotError", "act before begin")
        imgs = np.asarray(images)
        if imgs.shape != (len(self.runner.cams), 256, 256, 3):
            raise Refuse("ValueError", f"images: expected {(len(self.runner.cams), 256, 256, 3)}, got {imgs.shape}")
        t0 = time.time()
        chunk = self.runner.act(obs_from(imgs, state, self.runner.cams))
        self.calls += 1
        return {"chunk": np.asarray(chunk, np.float64), "model_s": round(time.time() - t0, 4)}

    def handle(self, msg: dict) -> dict:
        op = msg.pop("op", None)
        if op == "info":
            return self.info()
        if op == "begin":
            return self.begin(**msg)
        if op == "act":
            return self.act(**msg)
        if op == "ping":
            return {"pid": os.getpid()}
        raise Refuse("ValueError", f"unknown op {op!r}")


def serve(service: Service, path: str) -> None:
    if os.path.exists(path):
        os.unlink(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(4)
    print(f"policy service: {service.ckpt} ({service.format}, cams {service.runner.cams}) on {path}", flush=True)
    while True:
        conn, _ = srv.accept()
        with conn:
            while True:
                try:
                    msg = wire.recv(conn)
                except wire.WireError:
                    break
                op = msg.get("op")
                try:
                    reply = {"ok": True, **service.handle(dict(msg))}
                except Refuse as exc:
                    reply = {"ok": False, "kind": exc.kind, "error": exc.text}
                except Exception as exc:  # noqa: BLE001 - reported to the client
                    reply = {"ok": False, "kind": "crash", "error": f"{type(exc).__name__}: {exc}",
                             "trace": traceback.format_exc()[-4000:]}
                if op != "act" or not reply["ok"]:
                    print(f"{time.strftime('%H:%M:%S')} {op} -> " +
                          str({k: v for k, v in reply.items() if k not in ("chunk", "trace", "tasks")}), flush=True)
                try:
                    wire.send(conn, reply)
                except wire.WireError:
                    break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    from policy.run_skill import default_device
    serve(Service(args.ckpt, args.device or default_device()), args.socket)


if __name__ == "__main__":
    main()
