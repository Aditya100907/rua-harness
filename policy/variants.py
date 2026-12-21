"""Command-format variants (F3): dataset wrapper and the point-token policy.

Geometry: label points are stored in the world frame (policy/label_commands.py).
At frame t they are moved into the robot base frame of frame t, using the base
pose in the state vector (slots 0:7, quaternion xyzw). The two agent-view
cameras are fixed on the mobile base; their pose in the base frame was measured
in the simulator (identical across scenes and over a demo):
  left : t = (-0.5,  0.35, 1.05), q_xyzw = (-0.5562,  0.6775, -0.3768,  0.2994)
  right: t = (-0.5, -0.35, 1.05), q_xyzw = ( 0.6775, -0.5562,  0.2994, -0.3768)
  intrinsics: f = 221.703 px, c = (128, 128) at 256 x 256 (fovy 60 deg), OpenCV axes,
  image rows top-first (dataset orientation).

Point tokens: each point (grasp, place) goes through Fourier features and a small
MLP to one token of the language width, plus a learned slot embedding, and the
tokens are appended to the language tokens (mask False when a point is absent).
The DEM head itself is unchanged; it sees 32 + 2 language-stream tokens.
Pose path: 8 future gripper poses (position + quaternion in the current base
frame, every 8 frames = 0.4 s) become 8 such tokens.
Navigation goal (format sentence_goal): the stock sentence plus one token for the goal base pose in the
current robot frame (dx, dy, sin and cos of the heading error, distance). Only NavigateKitchen carries a goal;
every other task's token is masked out, so its conditioning is the plain sentence model's. Training goal = the
demo's final base pose; test goal = env.target_pos / target_ori (an oracle command, as commands_gt for points),
or a pose the agent supplies through run_skill.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation as R

CAM_IN_BASE = {
    "left": ((-0.5, 0.35, 1.05), (-0.5562, 0.6775, -0.3768, 0.2994)),
    "right": ((-0.5, -0.35, 1.05), (0.6775, -0.5562, 0.2994, -0.3768)),
}
K256 = np.array([[221.703, 0, 128.0], [0, 221.703, 128.0], [0, 0, 1]])
PATH_LEN, PATH_STRIDE = 8, 8
POINT_FORMATS = ("points_3d", "points_3d_rgb")
POINTMAP_FORMATS = ("points_3d", "points_3d_dist", "sentence_pm", "points_3d_pmdist")   # color replaced by a geometric image (depth)
# sentence_pm (research D15): the xyz point-map image of points_3d with the demo sentence as the command (no point
# tokens, no distance channels): separates the depth input from the 3D point.
DIST_FORMATS = ("points_3d_dist",)   # per-pixel distance to the grasp and place points + height (no point tokens)
# points_3d_pmdist (Adi Dec 5, Table 2 clean control): the xyz point map of points_3d (same depth input) plus two more
# channels, distance to the grasp and to the place point, and no point tokens. Its pair is points_3d (xyz point map +
# point tokens): same depth input, same target points, the target enters through the image here and as tokens there.
# The vision stem takes 5 channels: pretrained weights on xyz, zero-initialized weights on the two distance channels,
# so at step 0 the network equals the 3-channel one (and a points_3d run is the same net with those channels at 0).
WIDE_FORMATS = ("points_3d_pmdist",)
WIDE_CHANNELS = 5


def pmdist_to_image(pm: np.ndarray, grasp, place) -> np.ndarray:
    """[3, H, W] base-frame xyz + base-frame command points -> uint8 [H, W, 5]: the points_3d xyz image and the
    points_3d_dist grasp and place distance channels."""
    return np.concatenate([pointmap_to_image(pm), distmap_to_image(pm, grasp, place)[..., :2]], -1)


def prep_images(frames, size: int = 256, device=None):
    """dem.preprocess_images for 3-channel frames; for 5-channel ones (points_3d_pmdist) the same steps:
    [..., H, W, C] uint8 -> [..., C, size, size] float in [0, 1]."""
    import torch
    import torch.nn.functional as F
    x = frames if torch.is_tensor(frames) else torch.as_tensor(np.asarray(frames))
    if x.shape[-1] != WIDE_CHANNELS:
        from dem import preprocess_images
        return preprocess_images(frames, size=size, device=device)
    lead = x.shape[:-3]
    x = x.reshape(-1, *x.shape[-3:]).permute(0, 3, 1, 2)
    x = x.float() / 255.0 if x.dtype == torch.uint8 else x.float()
    if device is not None:
        x = x.to(device)
    if x.shape[-2:] != (size, size):
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return x.reshape(*lead, WIDE_CHANNELS, size, size).contiguous()


def widen_stem(vision, channels: int = WIDE_CHANNELS) -> None:
    """Give the vision encoder `channels` input channels: the first conv keeps its pretrained weights on channels
    0-2 and gets zeros on the rest; the normalization buffers get mean 0.5, std 0.25 on the new channels."""
    import torch
    conv = next(m for m in vision.modules() if isinstance(m, torch.nn.Conv2d))
    if conv.in_channels == channels:
        return
    new = torch.nn.Conv2d(channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                          bias=conv.bias is not None).to(conv.weight.device, conv.weight.dtype)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :conv.in_channels] = conv.weight
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    for name, m in vision.named_modules():
        for cn, c in m.named_children():
            if c is conv:
                setattr(m, cn, new)
    extra = channels - vision.px_mean.shape[1]
    vision.px_mean = torch.cat([vision.px_mean, torch.full((1, extra, 1, 1), 0.5).to(vision.px_mean)], 1)
    vision.px_std = torch.cat([vision.px_std, torch.full((1, extra, 1, 1), 0.25).to(vision.px_std)], 1)
_VISITS: dict = {}


def sample_rng(i: int, stream: int = 0) -> np.random.Generator:
    """Per-sample generator for the training noise (research 419, Dec 21: it used to be unseeded, so two runs of
    the same code saw different inputs). Seeded by the DataLoader worker's base seed (from the loader's generator,
    so from --seed), the sample index, how often this process has drawn it (new noise each epoch, also with
    persistent workers) and a stream id. Same --seed and worker count (both in config.json) = same noise."""
    import torch
    w = torch.utils.data.get_worker_info()
    base = w.seed if w is not None else torch.initial_seed()
    k = (int(i), stream)
    v = _VISITS[k] = _VISITS.get(k, -1) + 1
    return np.random.default_rng([base % (1 << 63), int(i), v, stream])


PM_RANGE = 1.5                              # metres: base-frame xyz in [-1.5, 1.5] -> [0, 1]


def distmap_to_image(pm: np.ndarray, grasp, place) -> np.ndarray:
    """[3, H, W] base-frame xyz + base-frame command points -> uint8 [H, W, 3]: distance to the grasp
    point, distance to the place point (0-1.5 m -> 255-0, nearer is brighter; absent point -> 0), and height
    (z in [-1.5, 1.5] m). The command enters through the vision path instead of as appended tokens."""
    xyz = np.nan_to_num(pm.transpose(1, 2, 0), nan=1e3)
    chans = []
    for p in (grasp, place):
        if p is None:
            chans.append(np.zeros(xyz.shape[:2]))
        else:
            d = np.linalg.norm(xyz - np.asarray(p)[None, None], axis=-1)
            chans.append(np.clip(1 - d / 1.5, 0, 1))
    chans.append(np.clip((np.nan_to_num(pm[2], nan=-PM_RANGE) + PM_RANGE) / (2 * PM_RANGE), 0, 1))
    return (np.stack(chans, -1) * 255).round().astype(np.uint8)


def pointmap_to_image(pm: np.ndarray) -> np.ndarray:
    """[3, H, W] base-frame xyz (NaN = invalid) -> uint8 [H, W, 3] image for the vision encoder."""
    x = np.nan_to_num((pm + PM_RANGE) / (2 * PM_RANGE), nan=0.0)
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)
TEXT_FORMATS = ("kv_text", "points_2d", "points_3d", "points_3d_rgb", "pose_path")
GOAL_FORMATS = ("sentence_goal",)
GOAL_TASKS = ("NavigateKitchen",)           # tasks whose command carries a base goal pose
GOAL_DIM = 5


def yaw_of(quat_xyzw) -> float:
    """Heading of a z-axis rotation (the mobile base) from its quaternion."""
    q = np.asarray(quat_xyzw)
    return float(2 * np.arctan2(q[2], q[3]))


def goal_features(pos, yaw, gpos, gyaw) -> np.ndarray:
    """Goal base pose (gpos xy, gyaw) seen from the robot at (pos xy, yaw): dx, dy, sin and cos of the heading
    error, distance. Robot frame: +x forward, +y left."""
    d = np.asarray(gpos[:2], dtype=np.float64) - np.asarray(pos[:2], dtype=np.float64)
    c, s = np.cos(-yaw), np.sin(-yaw)
    dx, dy = c * d[0] - s * d[1], s * d[0] + c * d[1]
    e = gyaw - yaw
    return np.array([dx, dy, np.sin(e), np.cos(e), np.hypot(dx, dy)], np.float32)


def goal_input(goal_world, state: np.ndarray | None) -> np.ndarray:
    """[1, GOAL_DIM + 1] policy input: goal features from the 16-number state, plus a mask (1 = goal given).
    goal_world = (x, y, yaw) in the world frame, or None (no goal: zeros, mask 0)."""
    out = np.zeros((1, GOAL_DIM + 1), np.float32)
    if goal_world is None or state is None:
        return out
    out[0, :GOAL_DIM] = goal_features(state[0:2], yaw_of(state[3:7]), goal_world[:2], float(goal_world[2]))
    out[0, GOAL_DIM] = 1.0
    return out


class GoalDataset:
    """Wraps RoboCasaDataset for sentence_goal: the stock sentence, plus s["points"] = goal_input of the demo's
    final base pose (hindsight goal) for GOAL_TASKS, with noise; other tasks get the masked zero input."""

    def __init__(self, base, point_noise_cm: float = 2.0, rot_noise_deg: float = 3.0):
        from policy.paths import source_task
        self.base, self.noise_m, self.rot_noise = base, point_noise_cm / 100.0, np.deg2rad(rot_noise_deg)
        self.norm_stats, self.tables, self.tasks = base.norm_stats, base.tables, base.tasks
        self.goal_task = [source_task(t) in GOAL_TASKS and not tb.get("composite")
                          for t, tb in zip(base.tasks, base.tables)]

    def __len__(self):
        return len(self.base)

    def instructions(self):
        return self.base.instructions()

    def sample_weights(self, *a, **k):
        return self.base.sample_weights(*a, **k)

    def goal_world(self, ti: int, ep: int) -> np.ndarray:
        tb = self.tables[ti]
        g = tb["states"][int(tb["starts"][ep]) + int(tb["lens"][ep]) - 1]
        return np.array([g[0], g[1], yaw_of(g[3:7])])

    def __getitem__(self, i: int) -> dict:
        s = self.base[i]
        ti, ep, t = s["task"], s["episode"], s["frame"]
        if not self.goal_task[ti]:
            s["points"] = goal_input(None, None)
            return s
        tb = self.tables[ti]
        state = tb["states"][int(tb["starts"][ep]) + t]
        rng = sample_rng(i)
        g = self.goal_world(ti, ep) + np.r_[rng.normal(0, self.noise_m, 2), rng.normal(0, self.rot_noise)]
        s["points"] = goal_input(g, state)
        return s


def world_to_base(p_world: np.ndarray, state: np.ndarray) -> np.ndarray:
    return R.from_quat(state[3:7]).inv().apply(np.asarray(p_world) - state[0:3])


def base_to_pixel(p_base: np.ndarray, cam: str) -> tuple[float, float, float]:
    """(u, v, depth) of a base-frame point in a 256 x 256 agent-view image."""
    t, q = CAM_IN_BASE[cam]
    pc = R.from_quat(q).inv().apply(np.asarray(p_base) - np.asarray(t))
    uvw = K256 @ pc
    # pixel-index coordinates with the half-pixel shift of simlib.camera.world_to_pixel
    return uvw[0] / uvw[2] - 0.5, uvw[1] / uvw[2] - 0.5, pc[2]


def draw_points(img: np.ndarray, pts: list, colors=((0, 255, 0), (255, 0, 0)), r: int = 4) -> np.ndarray:
    """Draw marks at (u, v) pixels; pts entries may be None. r <= 5: the original small dot (black outline +
    colored disk). r > 5: a high-contrast mark (black disk, white ring, colored centre), PROPOSALS P-2."""
    import cv2
    out = np.ascontiguousarray(img.copy())
    for p, c in zip(pts, colors):
        if p is None:
            continue
        u, v, z = p
        if z <= 0 or not (0 <= u < out.shape[1] and 0 <= v < out.shape[0]):
            continue
        uv = (int(round(u)), int(round(v)))
        if r <= 5:
            cv2.circle(out, uv, r + 1, (0, 0, 0), -1)
            cv2.circle(out, uv, r, c, -1)
        else:
            cv2.circle(out, uv, r + 2, (0, 0, 0), -1)
            cv2.circle(out, uv, r, (255, 255, 255), -1)
            cv2.circle(out, uv, max(2, r - 4), c, -1)
    return out


def base_to_world(p_base: np.ndarray, state: np.ndarray) -> np.ndarray:
    return R.from_quat(state[3:7]).apply(np.asarray(p_base)) + state[0:3]


def eef_pose_base(state: np.ndarray) -> np.ndarray:
    """[..., 7] end-effector position + quaternion in the base frame (straight from the state)."""
    return state[..., 7:14]


class CommandDataset:
    """Wraps RoboCasaDataset: replaces the text with the format's command text and adds geometry."""

    def __init__(self, base, fmt: str, labels_dir=None, point_noise_cm: float = 2.0, rot_noise_deg: float = 3.0,
                 name_dropout: float = 0.0, mark_radius: int = 4, mark_all_cams: bool = False,
                 noise_per_episode: bool = False, text_aug: float = 0.0, name_noise: float = 0.0,
                 primitives_dir=None):
        from pathlib import Path
        from policy import paths
        from policy.label_commands import load_labels
        self.base, self.fmt = base, fmt
        self.noise_m, self.rot_noise = point_noise_cm / 100.0, rot_noise_deg
        # name dropout: with this probability the object name in the command text becomes "object", so the
        # policy has to find the object from the point (same token as policy.commands_gt drop="name")
        self.name_dropout = name_dropout
        # PROPOSALS P-2: mark size, marks on every camera (incl. the wrist, projected with the per-frame camera
        # poses saved with the re-rendered depth), and point noise held fixed for the whole episode
        self.mark_radius, self.mark_all_cams, self.noise_per_episode = mark_radius, mark_all_cams, noise_per_episode
        # paraphrase augmentation (policy/paraphrase.py): with this probability the text the policy reads is one
        # of a fixed set of rewordings (names for kv_text formats, templates and names for the sentence format)
        self.text_aug = text_aug
        # PROPOSALS P-5 (name-noise mirror): this share of pick-like training episodes name another object in
        # the scene (the point stays on the true target). Chosen per episode, fixed. Training only.
        self.name_noise = name_noise
        self._var: dict = {}
        ld = Path(labels_dir) if labels_dir else paths.frames_base().parent / "labels"
        self.labels = [{lb["episode"]: lb for lb in load_labels(t, ld)} for t in base.tasks]
        self.norm_stats, self.tables, self.tasks = base.norm_stats, base.tables, base.tasks
        self.rng = None          # a fresh generator per sample, so DataLoader workers do not share noise
        self._pm = None
        # primitives track (policy/primitives.py): each frame's command is its demo segment's primitive name, and
        # the points are that segment's target (grasp slot) and goal (place slot); the action chunk stops at the
        # segment's end. Off (None) for every other run.
        self.prims = None
        if primitives_dir:
            from policy.primitives import load_segments
            self.prims = [load_segments(t, Path(primitives_dir)) for t in base.tasks]
            base.seg_end_fn = lambda ti, ep, t: self._segment(ti, ep, t)["end"]

    def __len__(self):
        return len(self.base)

    def _twin_meta(self, task: str) -> dict:
        from policy import paths
        if task not in paths.VIRTUAL_TASKS:
            return {}
        if not hasattr(self, "_tm"):
            from policy import twin_data
            self._tm = twin_data.load_meta()
        return self._tm

    def _text_variants(self, ti: int, ep: int) -> list[str]:
        """The fixed rewordings of episode `ep`'s text (cached per distinct base text)."""
        from policy.paraphrase import variants
        lb = self.labels[ti][ep]
        if self.fmt == "sentence":
            lb = {**lb, "lang": self.tables[ti]["instr"][ep]}
            key = ("s", lb["lang"], (lb["command"].get("object") or {}).get("name"),
                   (lb["command"].get("target") or {}).get("name"))
        else:
            key = ("k", lb["kv_text"], lb.get("lang", ""))
        if key not in self._var:
            self._var[key] = variants(lb, "sentence" if self.fmt == "sentence" else "kv_text")
        return self._var[key]

    def _noisy_name(self, ti: int, ep: int):
        """P-5: the wrong-name text for episode `ep` of task `ti` if it is one of the name-noise episodes, else
        None. Same draw every call (seeded by task and episode), so the episode's name is wrong in every frame."""
        from policy.paths import source_task
        if not self.name_noise or not source_task(self.tasks[ti]).startswith(("PickPlace", "CoffeeSetupMug")):
            return None
        rng = np.random.default_rng([int(ti), int(ep), 5_005])
        if rng.random() >= self.name_noise:
            return None
        return wrong_name_text(self.labels[ti][ep], rng)

    def _episodes(self):
        for ti, d in enumerate(self.labels):
            n = len(self.tables[ti]["instr"]) if self.fmt == "sentence" else None
            for ep in d:
                if n is None or ep < n:
                    yield ti, ep

    def _segment(self, ti: int, ep: int, t: int) -> dict:
        segs = self.prims[ti][ep]
        for sg in segs:
            if t < sg["end"]:
                return sg
        return segs[-1]

    def instructions(self):
        if getattr(self, "prims", None) is not None:
            from policy.primitives import prim_text
            return sorted({prim_text(sg["name"]) if sg["name"] != "whole" else self.labels[ti][ep]["kv_text"]
                           for ti, d in enumerate(self.prims) for ep, segs in d.items() for sg in segs
                           if sg["name"] != "whole" or ep in self.labels[ti]})
        if self.fmt == "sentence":
            texts = set(self.base.instructions())
            if self.text_aug:
                texts |= {v for ti, ep in self._episodes() for v in self._text_variants(ti, ep)}
            return sorted(texts)
        if self.fmt == "sentence_spatial":    # spatial variants are encoded lazily by DEM's cache
            return self.base.instructions()
        texts = {lb["kv_text"] for d in self.labels for lb in d.values()}
        if self.name_dropout:
            texts |= {dropped_name_text(lb) for d in self.labels for lb in d.values()}
        if self.name_noise:
            texts |= {t for ti, d in enumerate(self.labels) for ep in d
                      if (t := self._noisy_name(ti, ep)) is not None}
        if self.text_aug:
            texts |= {v for ti, ep in self._episodes() for v in self._text_variants(ti, ep)}
        return sorted(texts)

    def __getitem__(self, i: int) -> dict:
        s = self.base[i]
        ti, ep, t = s["task"], s["episode"], s["frame"]
        lb = self.labels[ti][ep]
        tb = self.tables[ti]
        if self.fmt == "sentence_spatial":
            # P2 third arm: the episode's own instruction, plus a spatial word in twin scenes
            meta = self._twin_meta(self.tasks[ti]).get(ep)
            if meta and meta.get("has_twin"):
                st0 = tb["states"][int(tb["starts"][ep])]
                word = spatial_word(meta["target_pos0"], meta["twin_pos"], st0)
                s["text"] = spatial_sentence(s["text"], meta.get("category", lb.get("object_cat", "")), word)
        elif self.fmt not in ("sentence", "sentence_pm"):
            s["text"] = lb["kv_text"]
            noisy = self._noisy_name(ti, ep) if self.name_noise else None
            if noisy is not None:
                s["text"] = noisy
            elif self.name_dropout and sample_rng(i, 1).random() < self.name_dropout:
                s["text"] = dropped_name_text(lb)
            elif self.text_aug:
                from policy.paraphrase import augment
                s["text"] = augment(s["text"], self._text_variants(ti, ep), self.text_aug, sample_rng(i, 2))
        elif self.text_aug:
            from policy.paraphrase import augment
            s["text"] = augment(s["text"], self._text_variants(ti, ep), self.text_aug, sample_rng(i, 2))
        if getattr(self, "prims", None) is not None:
            from policy.primitives import prim_text
            sg = self._segment(ti, ep, t)
            if sg["name"] != "whole":        # "whole" (policy/pickplace.py): an uncut demo keeps the whole-task command
                s["text"] = prim_text(sg["name"])
                lb = {"grasp_world": sg.get("target_world"), "place_world": sg.get("goal_world")}
        g = int(tb["starts"][ep]) + t
        state = tb["states"][g]
        rng = sample_rng(i) if self.rng is None else self.rng
        if self.noise_per_episode:      # same noise draw for every frame of this episode
            rng = np.random.default_rng(int(ti) * 1_000_003 + int(ep))
        pts, mask = [], []
        for key in ("grasp_world", "place_world"):
            p = lb.get(key)
            if p is None:
                pts.append(np.zeros(3)); mask.append(False)
            else:
                pb = world_to_base(np.asarray(p), state) + rng.normal(0, self.noise_m, 3)
                pts.append(pb); mask.append(True)
        if self.fmt == "points_2d":
            imgs = []
            for k, cam in enumerate(self.base.cams):
                if self.mark_all_cams:
                    from simlib.camera import world_to_pixel
                    if self._pm is None:
                        from policy.rerender import PointMapStore
                        self._pm = PointMapStore()
                    from policy.paths import source_task      # twin scenes share the source demo's camera poses
                    K, T = self._pm.camera(source_task(self.tasks[ti]), ep, t, cam, frame="world")
                    uv = []
                    for p, m in zip(pts, mask):
                        if not m:
                            uv.append(None)
                            continue
                        (u, v), z = world_to_pixel(base_to_world(p, state), K, T)
                        uv.append((u, v, z))
                    imgs.append(draw_points(s["images"][k], uv, r=self.mark_radius))
                elif cam in CAM_IN_BASE:
                    uv = [base_to_pixel(p, cam) if m else None for p, m in zip(pts, mask)]
                    imgs.append(draw_points(s["images"][k], uv, r=self.mark_radius))
                else:
                    imgs.append(s["images"][k])
            s["images"] = np.stack(imgs)
        if self.fmt in POINTMAP_FORMATS:
            if self._pm is None:
                from policy.rerender import PointMapStore
                self._pm = PointMapStore()
            pms = [self._pm.point_map(self.tasks[ti], ep, t, cam=c, frame="base") for c in self.base.cams]
            if self.fmt in DIST_FORMATS or self.fmt in WIDE_FORMATS:
                gp = pts[0] if mask[0] else None
                pp = pts[1] if mask[1] else None
                f = pmdist_to_image if self.fmt in WIDE_FORMATS else distmap_to_image
                s["images"] = np.stack([f(pm, gp, pp) for pm in pms])
            else:
                s["images"] = np.stack([pointmap_to_image(pm) for pm in pms])
            if s.get("masked"):          # masked fine-tune on a point map: gray outside robot + target, as RGB
                from policy.masking import apply_fill, dilate
                ms = self.base.mask_store
                for k, c in enumerate(self.base.cams):
                    m = ms.mask(tb["task"], ep, t, c)
                    if m is not None:
                        s["images"][k] = apply_fill(s["images"][k], dilate(m, 2))
        if self.fmt in POINT_FORMATS:
            s["points"] = np.concatenate([np.stack(pts).astype(np.float32),
                                          np.asarray(mask, np.float32)[:, None]], 1)   # [2, 4]
        if self.fmt == "pose_path":
            n = int(tb["lens"][ep])
            idx = int(tb["starts"][ep]) + np.minimum(t + PATH_STRIDE * np.arange(1, PATH_LEN + 1), n - 1)
            fut = tb["states"][idx]                                   # future states
            # future eef poses, expressed in the current base frame
            p_w = fut[:, 0:3] + R.from_quat(fut[:, 3:7]).apply(fut[:, 7:10])
            p_b = R.from_quat(state[3:7]).inv().apply(p_w - state[0:3]) + rng.normal(0, self.noise_m, (PATH_LEN, 3))
            q_w = R.from_quat(fut[:, 3:7]) * R.from_quat(fut[:, 10:14])
            q_b = R.from_quat(state[3:7]).inv() * q_w
            q_b = R.from_rotvec(rng.normal(0, np.deg2rad(self.rot_noise), (PATH_LEN, 3))) * q_b
            s["path"] = np.concatenate([p_b, q_b.as_quat()], 1).astype(np.float32)   # [8, 7]
        return s


def spatial_word(target_world, other_world, base_state) -> str:
    """Word that tells the target apart from its twin, seen from the robot (base frame: +x forward, +y left)."""
    a = world_to_base(np.asarray(target_world), base_state)
    b = world_to_base(np.asarray(other_world), base_state)
    dx, dy = a[0] - b[0], a[1] - b[1]
    if abs(dy) >= abs(dx):
        return "left" if dy > 0 else "right"
    return "farther" if dx > 0 else "closer"


def spatial_sentence(lang: str, category: str, word: str) -> str:
    """Insert the spatial word before the object's name: "Pick the honey bottle ..." -> "Pick the left honey bottle ..."."""
    name = category.replace("_", " ")
    i = lang.lower().find(name.lower())
    if i < 0:
        return f"{lang.rstrip('.')} (the {word} one)."
    return lang[:i] + word + " " + lang[i:]


def dropped_name_text(lb: dict) -> str:
    """The label's command text with the object name replaced by "object" (as commands_gt drop="name")."""
    from rua_harness.command import Command, Ref, to_policy_text
    c = lb["command"]
    cmd = Command(skill=c["skill"], object=Ref("object") if c.get("object") else None,
                  target=Ref(c["target"]["name"]) if c.get("target") else None,
                  source=c.get("source"), direction=c.get("direction"))
    return to_policy_text(cmd)


def wrong_name_text(lb: dict, rng) -> str | None:
    """The label's command text naming another object in the episode's scene (P-5 name noise). Candidates are the
    scene's other objects as in the distractor test (not the target, not containers or plates), by category,
    excluding the target's own category. None when the scene has no such object."""
    from rua_harness.command import Command, Ref, to_policy_text
    c = lb["command"]
    if not c.get("object"):
        return None
    own = c["object"]["name"]
    others = sorted({cat.replace("_", " ") for n, cat in (lb.get("objects") or {}).items()
                     if n != "obj" and cat and not n.startswith(("container", "plate"))
                     and cat.replace("_", " ") != own})
    if not others:
        return None
    cmd = Command(skill=c["skill"], object=Ref(others[int(rng.integers(len(others)))]),
                  target=Ref(c["target"]["name"]) if c.get("target") else None,
                  source=c.get("source"), direction=c.get("direction"))
    return to_policy_text(cmd)


def collate_variant(batch):
    from policy.data import collate
    out = collate(batch)
    for k in ("points", "path"):
        if k in batch[0]:
            out[k] = torch.as_tensor(np.stack([b[k] for b in batch]))
    return out


class Fourier(nn.Module):
    def __init__(self, dim_in: int, n: int = 16, scale: float = 10.0):
        super().__init__()
        self.register_buffer("B", torch.randn(dim_in, n) * scale, persistent=True)

    def forward(self, x):
        z = 2 * np.pi * x @ self.B
        return torch.cat([x, z.sin(), z.cos()], -1)


class GeoEncoder(nn.Module):
    """[B, N, d_in] -> [B, N, d_out] tokens, plus a learned per-slot embedding."""

    def __init__(self, d_in: int, n_slots: int, d_out: int, hidden: int = 256, n_fourier: int = 16):
        super().__init__()
        self.ff = Fourier(d_in, n_fourier)
        self.mlp = nn.Sequential(nn.Linear(d_in + 2 * n_fourier, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, d_out))
        self.slot = nn.Parameter(torch.randn(n_slots, d_out) * 0.02)

    def forward(self, x):
        return self.mlp(self.ff(x)) + self.slot


def _make_pointdem():
    from dem import DEM

    class PointDEM(DEM):
        """DEM plus geometric tokens appended to the language stream."""

        def __init__(self, config=None, fmt: str = "points_3d_rgb", **kw):
            super().__init__(config, **kw)
            self.rua_format = fmt
            d = self.language.embed_dim
            if fmt in POINT_FORMATS:
                self.geo = GeoEncoder(3, 2, d)
            elif fmt == "pose_path":
                self.geo = GeoEncoder(7, PATH_LEN, d)
            elif fmt in GOAL_FORMATS:
                self.geo = GeoEncoder(GOAL_DIM, 1, d)
            elif fmt in WIDE_FORMATS:      # no tokens: the target is in the image channels
                self.geo = None
                widen_stem(self.vision)
            else:
                raise ValueError(fmt)
            self._geo_cmd = None

        def _geo_tokens(self, points=None, path=None):
            if points is not None:
                tok = self.geo(points[..., :-1].float())      # last column = mask ([2, 4] points, [1, 6] goal)
                mask = points[..., -1] > 0.5
            else:
                tok = self.geo(path.float())
                mask = torch.ones(path.shape[:2], dtype=torch.bool, device=path.device)
            return tok, mask

        def set_geometry(self, points=None, path=None):
            """Store the geometric command used by `act` when none is passed ([N, d] or [1, N, d])."""
            def f(x):
                if x is None:
                    return None
                x = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
                return x[None] if x.ndim == 2 else x
            self._geo_cmd = (f(points), f(path))

        def _cond(self, vis_tokens, proprio, texts, lang, points, path):
            B = vis_tokens.shape[0]
            if self.geo is None:
                lt, lm = self._language_for(texts, lang, B)
                return self.build_cond(vis_tokens, lt, lm, proprio)
            if points is None and path is None:
                points, path = self._geo_cmd
            lt, lm = self._language_for(texts, lang, B)
            gt, gm = self._geo_tokens(None if points is None else points.to(self.device),
                                      None if path is None else path.to(self.device))
            if gt.shape[0] == 1 and B > 1:
                gt, gm = gt.expand(B, -1, -1), gm.expand(B, -1)
            lt = torch.cat([lt.to(gt.dtype), gt], 1)
            lm = torch.cat([lm, gm], 1)
            return self.build_cond(vis_tokens, lt, lm, proprio)

        def loss(self, images, proprio, actions, texts=None, lang=None, vis_tokens=None, points=None, path=None):
            if vis_tokens is None:
                vis_tokens = self.encode_vision(images)
            cond = self._cond(vis_tokens, proprio, texts, lang, points, path)
            x = self.action_norm.normalize(actions.to(self.device).float()).to(self.compute_dtype)
            return self.objective.loss(self.head, x, cond)

        @torch.no_grad()
        def act(self, images, proprio, texts=None, lang=None, vis_tokens=None, nfe=1, z0=None, points=None, path=None):
            if vis_tokens is None:
                vis_tokens = self.encode_vision(images)
            if isinstance(texts, str):
                texts = [texts]
            cond = self._cond(vis_tokens, proprio, texts, lang, points, path)
            z = self.objective.sample(self.head, cond, self.config.chunk, self.config.action_dim, nfe=nfe, z0=z0)
            return self.action_norm.unnormalize(z.float())

        def parameter_groups(self, lr_head=1e-4, lr_vision=5e-5):
            g = super().parameter_groups(lr_head, lr_vision)
            if self.geo is not None:
                g[0]["params"] = g[0]["params"] + list(self.geo.parameters())
            return g

        def save(self, path, include_frozen=False):
            super().save(path, include_frozen)
            ck = torch.load(path, map_location="cpu", weights_only=True)
            ck["rua_format"] = self.rua_format
            torch.save(ck, path)

        @classmethod
        def load(cls, path, map_location="cpu", **overrides):
            from dataclasses import replace
            from dem.policy import DEMConfig, _build_normalizer, _freeze
            ck = torch.load(path, map_location=map_location, weights_only=True)
            cfg = DEMConfig.from_dict(ck["config"], ignore_unknown=True)
            sd = ck["state_dict"]
            has_vision = any(k.startswith("vision.") for k in sd)
            build_cfg = replace(cfg, vision_pretrained=cfg.vision_pretrained and not has_vision)
            model = cls(build_cfg, fmt=ck["rua_format"])
            model.config = cfg
            spec = ck.get("normalizers", {})
            model.action_norm = _build_normalizer(cfg.action_dim, spec.get("action", 1))
            model.proprio_norm = _build_normalizer(cfg.proprio_dim, spec.get("proprio", 1))
            missing, unexpected = model.load_state_dict(sd, strict=False)
            omitted = tuple(ck.get("omitted_prefixes", []))
            bad = [k for k in missing if not k.startswith(omitted)]
            if bad or unexpected:
                raise RuntimeError(f"checkpoint mismatch: missing {bad[:5]}, unexpected {unexpected[:5]}")
            if cfg.freeze_vision:
                _freeze(model.vision)
            return model

    return PointDEM


class _Lazy:
    _cls = None

    def __getattr__(self, name):
        raise AttributeError(name)


def __getattr__(name):           # `from policy.variants import PointDEM` builds the class on first use
    if name == "PointDEM":
        if _Lazy._cls is None:
            _Lazy._cls = _make_pointdem()
        return _Lazy._cls
    raise AttributeError(name)
