"""Test-time masking (Adi's test 3, new-kitchen generalization): show the policy only the target object, the
target fixture and the robot; every other pixel becomes a constant gray (or a blur). docs/research_journal.md, test 3.

Two sources of the keep-mask:
* oracle: MuJoCo geom segmentation (simulator ground truth). A LABELLED upper bound, never the agent's input.
* sam3:   SAM 3 (policy/sam3_worker.py, CPU child process) on the camera images, prompted with the object and
          fixture names parsed from the sentence. The robot's own pixels come from its body model at its measured
          joint angles (rendered robot geoms only: the self-model a real arm gets from its URDF), not from scene
          ground truth. Between SAM 3 refreshes the last target mask is reused; the wrist camera gets the target
          mask transferred through depth: wrist pixels whose 3D point lies within `transfer_cm` of a 3D point of
          the last left-camera target mask (depth + camera poses from kinematics; no scene ground truth).

The robot stays visible in both modes: masking it would remove the gripper the policy always saw in training.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROBOT_PREFIXES = ("robot0_", "gripper0_", "mobilebase0_")
GRAY = 128
FIXTURE_WORDS = ["microwave", "drawer", "cabinet", "sink", "stove", "fridge", "dishwasher", "toaster oven",
                 "toaster", "kettle", "coffee machine", "blender", "stand mixer", "counter", "faucet", "oven"]


# ------------------------------------------------------------------ names from the sentence (perception side)

def parse_names(sentence: str) -> tuple[str | None, str | None]:
    """(object, fixture) named in a RoboCasa-style sentence, words only.

    'Pick the honey bottle from the counter and place it in the cabinet.' -> ('honey bottle', 'cabinet')
    'Open the right drawer.' -> (None, 'drawer');  'Press the start button on the microwave.' -> (None, 'microwave')
    The fixture is the last fixture word in the sentence (the destination for pick-and-place).
    """
    s = sentence.lower().strip().rstrip(".")
    obj = None
    m = re.search(r"pick (?:up )?(?:the |a |an )?(.+?) (?:from|off|out of) ", s)
    if m:
        obj = m.group(1).strip()
    hits = [(mm.start(), mm.end(), w) for w in FIXTURE_WORDS
            for mm in re.finditer(r"\b" + re.escape(w) + r"s?\b", s)]
    # drop a match inside a longer one ("oven" and "toaster" inside "toaster oven")
    hits = [h for h in hits if not any(o[0] <= h[0] and h[1] <= o[1] and o != h for o in hits)]
    return obj, (max(hits)[2] if hits else None)


# ------------------------------------------------------------------ simulator geometry (oracle + robot self-model)

def geom_tables(env, task: str) -> dict[str, np.ndarray]:
    """bool [ngeom] tables: 'robot' (arm, gripper, base) and 'target' (target object + target fixture)."""
    from simlib.truth import TASK_TARGETS, _fixture, object_geom_ids
    m = env.sim.model
    body = [m.body_id2name(int(m.geom_bodyid[g])) or "" for g in range(m.ngeom)]
    robot = np.array([b.startswith(ROBOT_PREFIXES) for b in body])
    target = np.zeros(m.ngeom, bool)
    spec = TASK_TARGETS.get(task, {})
    fx = _fixture(env, spec["fixture"]) if spec.get("fixture") else None
    if fx is not None:
        target |= np.array([b == fx.name or b.startswith(fx.name + "_") for b in body])
    if spec.get("object"):
        target[object_geom_ids(env, spec["object"])] = True
    return {"robot": robot, "target": target}


def seg_ids(env, cam: str, size: int = 256) -> np.ndarray:
    """[H, W] geom id per pixel (-1 none), dataset orientation (rows flipped as policy/sim.images)."""
    from policy.sim import CAMERAS
    from simlib.camera import segmentation
    return segmentation(env, CAMERAS.get(cam, cam), size, size)


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask
    out = mask.copy()
    H, W = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy * dy + dx * dx > r * r:
                continue
            ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
            xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
            out[ys, xs] |= mask[yd, xd]
    return out


def apply_fill(img: np.ndarray, keep: np.ndarray, fill: str = "gray") -> np.ndarray:
    if fill == "blur":
        from scipy.ndimage import gaussian_filter
        bg = gaussian_filter(img.astype(np.float32), sigma=(8, 8, 0)).astype(np.uint8)
    else:
        bg = np.full_like(img, GRAY)
    return np.where(keep[..., None], img, bg)


def _key(cells: np.ndarray) -> np.ndarray:
    """int64 key of integer 3D cells (|cell| < 2^20)."""
    c = cells + (1 << 20)
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


# ------------------------------------------------------------------ SAM 3 child process

class Sam3Client:
    def __init__(self, python: str | None = None, ckpt: str | None = None, resolution: int = 1008, threads: int = 0):
        python = python or os.environ.get("SAM3_PYTHON", "/nfs/roberts/project/pi_dr877/ak3288/envs/sam3/bin/python")
        ckpt = ckpt or os.environ.get("SAM3_CKPT", "/nfs/roberts/scratch/pi_dr877/ak3288/models/sam3/sam3.pt")
        worker = Path(__file__).with_name("sam3_worker.py")
        env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONPATH="")
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env.pop(k, None)
        self.p = subprocess.Popen([python, str(worker), "--ckpt", ckpt, "--resolution", str(resolution),
                                   "--threads", str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env, bufsize=1)
        line = self.p.stdout.readline()
        if not line or not json.loads(line).get("ready"):
            raise RuntimeError(f"SAM 3 worker did not start: {line!r}")
        self.tmp = Path(tempfile.mkdtemp(prefix="sam3_"))
        self.n = 0
        self.seconds = 0.0

    def segment(self, imgs: np.ndarray, prompts: list[str], min_score: float = 0.1, max_masks: int = 8):
        """imgs uint8 [K, H, W, 3] -> [K][len(prompts)] list of (masks [n, H, W], scores [n])."""
        self.n += 1
        ip, op = self.tmp / f"in{self.n}.npy", self.tmp / f"out{self.n}.npz"
        np.save(ip, np.ascontiguousarray(imgs, dtype=np.uint8))
        self.p.stdin.write(json.dumps({"img": str(ip), "prompts": prompts, "min_score": min_score,
                                       "max_masks": max_masks, "out": str(op)}) + "\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if not r.get("ok"):
            raise RuntimeError(f"SAM 3 worker: {r}")
        self.seconds += r["sec"]
        z = np.load(op)
        out = [[(z[f"m_{k}_{j}"], z[f"s_{k}_{j}"]) for j in range(len(prompts))] for k in range(len(imgs))]
        ip.unlink(missing_ok=True)
        op.unlink(missing_ok=True)
        return out

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


# ------------------------------------------------------------------ the masker the policy runner calls

class Masker:
    """mode 'oracle' or 'sam3'. Call reset() after each env reset, then masked = masker(env, obs, imgs, cams)."""

    def __init__(self, mode: str, fill: str = "gray", dilate_px: int = 2, refresh: int = 1, fixture_score: float = 0.5,
                 object_score: float = 0.05, transfer_cm: float = 2.0, sam3: Sam3Client | None = None,
                 snap_dir: Path | None = None):
        if mode not in ("oracle", "sam3", "sam3_ball"):
            raise ValueError(mode)
        self.mode, self.fill, self.dilate_px, self.refresh = mode, fill, dilate_px, max(1, refresh)
        self.fixture_score, self.object_score, self.transfer_cm = fixture_score, object_score, transfer_cm
        self.sam3 = sam3 if mode in ("sam3", "sam3_ball") else None
        if mode in ("sam3", "sam3_ball") and self.sam3 is None:
            self.sam3 = Sam3Client(threads=int(os.environ.get("SAM3_THREADS", "0")),
                                   resolution=int(os.environ.get("SAM3_RES", "1008")))
        self.snap_dir = snap_dir

    def reset(self, env, task: str, sentence: str, tag: str = ""):
        self.tables = geom_tables(env, task)
        self.obj, self.fixture = parse_names(sentence)
        self.prompts = [p for p in (self.obj, self.fixture) if p]
        if self.mode == "sam3_ball":          # research D24: SAM 3 for the fixture only; the object is a 3D ball
            self.prompts = [p for p in (self.fixture,) if p]
        self.ball_center, self.ball_m = None, 0.06    # sam3_ball: set by the caller to the command's grasp point
        self.calls, self.tag = 0, tag
        self.last_target: dict[str, np.ndarray] = {}
        self.target_pts = None
        self.stats = {"keep": [], "iou": [], "found_obj": [], "found_fix": [], "sam_calls": 0}

    # ---- per-camera keep masks
    def _oracle(self, env, cams):
        out = {}
        for c in cams:
            ids = seg_ids(env, c)
            valid = ids >= 0
            idc = np.where(valid, ids, 0)
            out[c] = (valid & self.tables["robot"][idc], valid & self.tables["target"][idc])
        return out

    def _sam_target(self, env, obs, imgs, cams, robot):
        """target keep-mask per camera from SAM 3 (left) and depth transfer (wrist), refreshed every `refresh`."""
        from simlib.camera import views
        from policy.sim import CAMERAS
        need = self.calls % self.refresh == 0 or not self.last_target
        sam_cams = [c for c in cams if c != "wrist"] if "left" in cams else list(cams)
        if need and self.prompts:
            res = self.sam3.segment(imgs[[cams.index(c) for c in sam_cams]], self.prompts, min_score=0.03)
            self.stats["sam_calls"] += 1
            for c, per_prompt in zip(sam_cams, res):
                m = np.zeros(imgs.shape[1:3], bool)
                for name, (ms, sc) in zip(self.prompts, per_prompt):
                    is_obj = name == self.obj
                    thr = self.object_score if is_obj else self.fixture_score
                    sel = [k for k in range(len(sc)) if sc[k] >= thr]
                    if is_obj:
                        sel = sel[:1]                       # one object instance: the best
                    elif not sel and len(sc) and sc[0] >= 0.03:
                        sel = [0]                           # weak fixture match: keep the best one only
                    self.stats["found_obj" if is_obj else "found_fix"].append(int(bool(sel)))
                    for k in sel:
                        m |= ms[k]
                m &= ~robot[c]                              # SAM's "cabinet" can swallow the arm; robot is separate
                self.last_target[c] = m
            # 3D points of the agent-view target mask, for the wrist camera
            if "wrist" in cams and any(c in self.last_target for c in sam_cams):
                v = views(env, obs, [CAMERAS[c] for c in sam_cams])
                pts = []
                for c in sam_cams:
                    pm = v[CAMERAS[c]].point_map()
                    sel = self.last_target[c] & np.isfinite(pm).all(-1)
                    pts.append(pm[sel])
                self.target_pts = np.concatenate(pts) if pts else None
        out = {c: self.last_target.get(c, np.zeros(imgs.shape[1:3], bool)) for c in sam_cams}
        if "wrist" in cams and "wrist" not in sam_cams:
            out["wrist"] = self._transfer(env, obs)
        return out

    def _ball(self, env, obs, cams):
        """Pixels whose depth point lies within ball_m of ball_center (world), per camera."""
        from simlib.camera import views
        from policy.sim import CAMERAS
        v = views(env, obs, [CAMERAS[c] for c in cams])
        out = {}
        for c in cams:
            pm = v[CAMERAS[c]].point_map()
            d = np.linalg.norm(pm - np.asarray(self.ball_center, float)[None, None, :], axis=-1)
            out[c] = np.isfinite(d) & (d <= self.ball_m)
        return out

    def _transfer(self, env, obs):
        from simlib.camera import views
        from policy.sim import CAMERAS
        if self.target_pts is None or not len(self.target_pts):
            return np.zeros((256, 256), bool)
        v = views(env, obs, [CAMERAS["wrist"]])[CAMERAS["wrist"]]
        pm = v.point_map()
        H, W = pm.shape[:2]
        cell = self.transfer_cm / 100.0
        grid = np.unique(np.floor(self.target_pts / cell).astype(np.int64), axis=0)
        offs = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3)
        keys = np.unique(_key((grid[:, None, :] + offs[None]).reshape(-1, 3)))
        ok = np.isfinite(pm).all(-1).reshape(-1)
        q = np.floor(np.nan_to_num(pm, nan=0.0) / cell).astype(np.int64).reshape(-1, 3)
        hit = np.isin(_key(q), keys) & ok
        return hit.reshape(H, W)

    def __call__(self, env, obs, imgs: np.ndarray, cams: list[str], rgb: np.ndarray | None = None) -> np.ndarray:
        """Gray out imgs outside robot + target. rgb: the color images SAM 3 should read when imgs are not color
        (point-map images); default imgs."""
        cams = list(cams)
        orc = self._oracle(env, cams)                       # robot self-model always; target for oracle / grading
        robot = {c: orc[c][0] for c in cams}
        if self.mode == "oracle":
            target = {c: orc[c][1] for c in cams}
        else:
            target = self._sam_target(env, obs, imgs if rgb is None else rgb, cams, robot)
            if self.mode == "sam3_ball" and self.ball_center is not None:
                ball = self._ball(env, obs, cams)
                target = {c: target.get(c, np.zeros(imgs.shape[1:3], bool)) | ball[c] for c in cams}
            self.stats["iou"].append(float(np.mean([iou(target[c], orc[c][1]) for c in cams])))
        out = []
        for k, c in enumerate(cams):
            keep = dilate(robot[c] | target[c], self.dilate_px)
            self.stats["keep"].append(float(keep.mean()))
            out.append(apply_fill(imgs[k], keep, self.fill))
        out = np.stack(out)
        if self.snap_dir is not None and self.calls in (0, 10):
            import imageio
            self.snap_dir.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(self.snap_dir / f"{self.tag}_call{self.calls:03d}.png",
                            np.concatenate([np.concatenate(list(imgs), 1), np.concatenate(list(out), 1)], 0))
        self.calls += 1
        return out

    def summary(self) -> dict:
        s = self.stats
        mean = lambda v: round(float(np.mean(v)), 3) if v else ""
        return {"mask": self.mode, "mask_fill": self.fill, "mask_prompts": "|".join(self.prompts),
                "mask_keep_frac": mean(s["keep"]), "mask_iou": mean(s["iou"]),
                "mask_found_obj": mean(s["found_obj"]), "mask_found_fix": mean(s["found_fix"]),
                "mask_sam_calls": s["sam_calls"]}
