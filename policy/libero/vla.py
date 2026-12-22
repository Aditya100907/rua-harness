"""Public LIBERO VLAs inside our LIBERO loop (section 11 item 2, research 429 arms L2 and L3).

Each VLA needs its own Python environment, so it runs as a server there and policy.libero.full_system talks to it
over a local socket (standard library only), as policy/groot.py does for RoboCasa:

    python policy/libero/vla.py serve --kind pi05 --model-path CKPT --addr 127.0.0.1:6101     # envs/lerobot_pi
    python policy/libero/vla.py serve --kind groot17 --model-path CKPT/libero_10 --addr ...    # envs/groot_n17
    python -m policy.libero.full_system episode|solo --policy pi05 --vla 127.0.0.1:6101 ...  # envs/libero

Both sides read the connection key from RUA_VLA_KEY.

Inputs follow each checkpoint's own LIBERO eval code (file 409 list):
- images: both cameras rotated 180 degrees from the raw robosuite render (img[::-1, ::-1]), rendered at 256 px;
- state: eef position, eef axis-angle (robosuite quat2axisangle of the xyzw quaternion), 2 gripper joints = 8;
- language: the text given (the step's libero_90 task language, or the full LIBERO-10 instruction when solo).
Outputs are returned in the LIBERO env's convention (gripper +1 close, -1 open):
- pi05 (lerobot/pi05_libero_finetuned_v044): actions are already in that convention (LeRobot passes them raw);
- groot17 (nvidia/GR00T-N1.7-LIBERO libero_10): gripper in [0, 1] with 1 = open; mapped as in
  gr00t/eval/sim/LIBERO/libero_env.py: normalize to [-1, 1], sign, invert.
The flow-matching noise is seeded per call from the client's seed, so reruns repeat.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

STATE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")
EXECUTE = {"pi05": 10, "groot17": 8}      # LeRobot's documented pi0.5 LIBERO eval (n_action_steps=10, chunk 50);
                                          # NVIDIA's N1.7 LIBERO eval (--n-action-steps 8 of 16)


def _addr(s: str) -> tuple[str, int]:
    host, port = s.rsplit(":", 1)
    return host, int(port)


def _key() -> bytes:
    k = os.environ.get("RUA_VLA_KEY", "")
    if not k:
        raise SystemExit("set RUA_VLA_KEY (any random string) for the server and the client")
    return k.encode()


# ------------------------------------------------------------------ client side (libero env)
def quat2axisangle(q) -> np.ndarray:
    """robosuite transform_utils.quat2axisangle (xyzw), as both checkpoints' eval code copies it."""
    q = np.asarray(q, np.float64).copy()
    q[3] = min(max(q[3], -1.0), 1.0)
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * np.arccos(q[3]) / den


def vla_state(obs: dict) -> np.ndarray:
    return np.concatenate([np.asarray(obs["robot0_eef_pos"], np.float64), quat2axisangle(obs["robot0_eef_quat"]),
                           np.asarray(obs["robot0_gripper_qpos"], np.float64)]).astype(np.float32)


def vla_images(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Raw render rotated 180 degrees (both axes), as LeRobot's LiberoProcessorStep and GR00T's libero_env do."""
    f = lambda x: np.ascontiguousarray(np.asarray(x, np.uint8)[::-1, ::-1])
    return f(obs["agentview_image"]), f(obs["robot0_eye_in_hand_image"])


class VLARunner:
    """The parts of LiberoPolicyRunner that full_system.run_step uses. The VLA gets sentences only: set_points is a
    no-op, and set_task takes the sentence (run_step passes the step's libero_90 language for a sentence runner)."""
    sentence = True

    def __init__(self, addr: str, kind: str):
        from multiprocessing.connection import Client
        self.kind, self.text, self.env, self.seed, self.calls = kind, "", None, 0, 0
        self.conn = Client(_addr(addr), authkey=_key())
        self.conn.send({"op": "ping"})
        info = self.conn.recv()
        if info.get("kind") != kind:
            raise SystemExit(f"server runs {info.get('kind')}, client asked for {kind}")
        self.info = info

    def set_task(self, task, text, *args, **kw) -> dict:
        self.text = text
        return {"text": text}

    def set_points(self, *args, **kw) -> None:
        return None

    def act(self, obs: dict) -> np.ndarray:
        im, wr = vla_images(obs)
        self.conn.send({"op": "act", "image": im, "wrist": wr, "state": vla_state(obs), "text": self.text,
                        "seed": int(self.seed) * 1000 + self.calls})
        self.calls += 1
        out = self.conn.recv()
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError("VLA server: " + out["error"])
        return np.asarray(out, np.float64)


def groot_gripper(g) -> np.ndarray:
    """GR00T LIBERO gripper [0, 1] (1 = open) -> env -1 open / +1 close: normalize_gripper_action (binarized) then
    invert_gripper_action, as gr00t/eval/sim/LIBERO/libero_env.py."""
    return -np.sign(2.0 * np.asarray(g, np.float64) - 1.0)


# ------------------------------------------------------------------ server side (VLA env)
class Pi05:
    def __init__(self, path: str, device: str = "cuda"):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05 import PI05Policy
        self.torch = torch
        self.pol = PI05Policy.from_pretrained(path).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.pol.config, path, preprocessor_overrides={"device_processor": {"device": device}})
        c = self.pol.config
        self.info = {"kind": "pi05", "chunk": c.chunk_size, "n_action_steps_config": c.n_action_steps,
                     "image_resolution": list(c.image_resolution), "empty_cameras": c.empty_cameras}

    def __call__(self, req: dict) -> np.ndarray:
        t = self.torch
        im = lambda x: t.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 255.0
        batch = {"observation.images.image": im(req["image"]), "observation.images.image2": im(req["wrist"]),
                 "observation.state": t.as_tensor(req["state"], dtype=t.float32), "task": req["text"]}
        b = self.pre(batch)
        t.manual_seed(int(req.get("seed", 0)))
        with t.inference_mode():
            a = self.pol.predict_action_chunk(b)          # [1, chunk, 7], normalized
        a = self.post(a)                                  # unnormalized (mean/std), on cpu
        return np.asarray(a.float().cpu().numpy()[0], np.float64)


class Groot17:
    def __init__(self, path: str, device: str = "cuda"):
        import torch
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
        self.torch = torch
        tag = EmbodimentTag.resolve("LIBERO_PANDA")
        self.pol = Gr00tSimPolicyWrapper(Gr00tPolicy(embodiment_tag=tag, model_path=path, device=device, strict=True))
        self.info = {"kind": "groot17", "embodiment": str(tag)}

    def __call__(self, req: dict) -> np.ndarray:
        s = np.asarray(req["state"], np.float32)
        obs = {"video.image": req["image"][None, None], "video.wrist_image": req["wrist"][None, None]}
        for i, k in enumerate(STATE_KEYS):
            obs[f"state.{k}"] = s[i:i + 1][None, None]
        obs["state.gripper"] = s[6:8][None, None]
        obs["annotation.human.action.task_description"] = (req["text"],)
        self.torch.manual_seed(int(req.get("seed", 0)))
        out = self.pol.get_action(obs)
        act = out[0] if isinstance(out, tuple) else out
        a = np.concatenate([np.asarray(act[f"action.{k}"], np.float64)[0].reshape(-1, 1)
                            for k in STATE_KEYS + ("gripper",)], axis=1)
        a[:, 6] = groot_gripper(a[:, 6])
        return a


def serve(a) -> None:
    from multiprocessing.connection import Listener
    model = {"pi05": Pi05, "groot17": Groot17}[a.kind](a.model_path, a.device)
    print("VLA_SERVER_READY", model.info, flush=True)
    with Listener(_addr(a.addr), authkey=_key()) as lis:
        while True:
            conn = lis.accept()
            try:
                while True:
                    req = conn.recv()
                    if req.get("op") == "ping":
                        conn.send(model.info)
                        continue
                    try:
                        conn.send(model(req))
                    except Exception as e:      # report to the client, keep serving
                        import traceback
                        traceback.print_exc()
                        conn.send({"error": f"{type(e).__name__}: {e}"})
            except EOFError:
                conn.close()
                if a.once:
                    return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("serve",))
    ap.add_argument("--kind", choices=("pi05", "groot17"), required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--addr", default="127.0.0.1:6101")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--once", action="store_true", help="exit after the first client disconnects")
    serve(ap.parse_args())


if __name__ == "__main__":
    main()
