"""GR00T N1.5 (robocasa-benchmark checkpoint) inside our own evaluation, on the same seeds as our policies.

GR00T needs its own Python environment, so it runs as a server there and `policy.eval` talks to it over a local
socket (standard library only):

    python policy/groot.py serve --model-path CKPT --addr 127.0.0.1:6001      # in the groot environment
    python -m policy.eval --groot 127.0.0.1:6001 --execute 16 --tasks ...     # in the dem environment

Both sides read the connection key from RUA_GROOT_KEY. Input keys, the 4 denoising steps and the 0/1 gripper and
base-mode outputs follow the benchmark's scripts/run_eval.py and robocasa/wrappers/gym_wrapper.py.
"""
from __future__ import annotations

import argparse
import os
import threading

import numpy as np

# 16-number state and 12-number action in LeRobot order (meta/modality.json of the datasets)
STATE = {"base_position": (0, 3), "base_rotation": (3, 7), "end_effector_position_relative": (7, 10),
         "end_effector_rotation_relative": (10, 14), "gripper_qpos": (14, 16)}
ACTION = {"base_motion": (0, 4), "control_mode": (4, 5), "end_effector_position": (5, 8),
          "end_effector_rotation": (8, 11), "gripper_close": (11, 12)}
BINARY = ("control_mode", "gripper_close")
CAMS = {"left": "robot0_agentview_left", "right": "robot0_agentview_right", "wrist": "robot0_eye_in_hand"}


def build_obs(images: np.ndarray, cams: list[str], state: np.ndarray, text: str) -> dict:
    """uint8 [K, H, W, 3] and the 16-number state -> GR00T's input, with batch and time axes of 1."""
    obs = {f"video.{CAMS[c]}": images[i][None, None] for i, c in enumerate(cams)}
    s = np.asarray(state, dtype=np.float32)
    obs.update({f"state.{k}": s[a:b][None, None] for k, (a, b) in STATE.items()})
    obs["annotation.human.task_description"] = np.array([text])
    return obs


def parse_action(out: dict) -> np.ndarray:
    """GR00T's output dict (batch of 1) -> [H, 12] in LeRobot order, with gripper and base mode as -1 / +1."""
    n = np.asarray(out["action.end_effector_position"]).shape[1]
    a = np.zeros((n, 12), dtype=np.float64)
    for k, (s, e) in ACTION.items():
        v = np.asarray(out[f"action.{k}"], dtype=np.float64)[0].reshape(n, e - s)
        a[:, s:e] = np.where(v < 0.5, -1.0, 1.0) if k in BINARY else v
    return a


def _addr(s: str) -> tuple[str, int]:
    host, port = s.rsplit(":", 1)
    return host, int(port)


def _key() -> bytes:
    k = os.environ.get("RUA_GROOT_KEY", "")
    if not k:
        raise SystemExit("set RUA_GROOT_KEY (any random string) for the server and the clients")
    return k.encode()


class GrootRunner:
    """The parts of eval.PolicyRunner that policy.eval uses for a sentence policy."""
    format, objective, nfe, z0 = "sentence", "fm", 4, "random"

    def __init__(self, addr: str):
        from multiprocessing.connection import Client
        self.cams, self.cfg, self.cmd, self.env = ["left", "right", "wrist"], {}, None, None
        self.text, self.episode_seed, self.calls = "", 0, 0
        self.conn = Client(_addr(addr), authkey=_key())

    def set_task(self, task, instruction, env=None, cmd_opts=None, rng=None) -> dict:
        on = sorted(k for k, v in (cmd_opts or {}).items()
                    if isinstance(v, (bool, int, float, str)) and v and k != "referent_min_cm")
        if on:
            raise ValueError(f"GR00T takes the plain instruction only, not {on}")
        self.text, self.calls = instruction, 0
        return {"text": instruction}

    def act(self, obs: dict, extra=None) -> np.ndarray:
        from policy import sim
        # the noise seed depends on the episode and the call only, so sharding does not change results
        seed = int(np.random.SeedSequence([self.episode_seed, self.calls]).generate_state(1)[0])
        self.calls += 1
        self.conn.send((seed, build_obs(sim.images(obs, self.cams), self.cams, sim.state16(obs), self.text)))
        out = self.conn.recv()
        if "error" in out:
            raise RuntimeError(f"GR00T server: {out['error']}")
        return parse_action(out)


def serve_forever(predict, listener) -> None:
    """One thread per client; `predict(seed, obs)` runs under a lock."""
    lock = threading.Lock()

    def client(conn):
        with conn:
            while True:
                try:
                    seed, obs = conn.recv()
                except (EOFError, ConnectionResetError):
                    return
                try:
                    with lock:
                        out = {k: np.asarray(v) for k, v in predict(seed, obs).items()}
                except Exception as e:                     # the client raises, so the episode is not scored
                    out = {"error": repr(e)}
                conn.send(out)
    while True:
        try:
            conn = listener.accept()
        except OSError:                                    # listener closed
            return
        threading.Thread(target=client, args=(conn,), daemon=True).start()


def load_groot(model_path: str):
    import torch
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.policy import Gr00tPolicy
    dc = DATA_CONFIG_MAP["panda_omron"]
    pol = Gr00tPolicy(model_path=model_path, modality_config=dc.modality_config(), modality_transform=dc.transform(),
                      embodiment_tag="new_embodiment", denoising_steps=4)

    def predict(seed, obs):
        torch.manual_seed(seed)
        return pol.get_action(obs)
    predict.policy = pol                       # policy/latency_bench.py counts its parameters
    return predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["serve"])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--addr", default="127.0.0.1:6001")
    a = ap.parse_args()
    from multiprocessing.connection import Listener
    key = _key()
    predict = load_groot(a.model_path)
    with Listener(_addr(a.addr), backlog=64, authkey=key) as li:
        print("GROOT_SERVER_READY", a.addr, flush=True)
        serve_forever(predict, li)


if __name__ == "__main__":
    main()
