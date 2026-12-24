"""Real-arm demos -> the files policy.train reads (R6). Fixed-base arm, scene camera ("left") + wrist camera ("wrist").

Input, one folder per episode, <raw>/<Task>/ep_000, ep_001, ... (what the recorder writes, 20 Hz, T frames):
  episode.json   {"sentence": "Open the drawer.", "skill": "open", "object": "drawer", "target": null, "source": null,
                  "clicks": {"grasp": ["left", u, v], "place": null},   pixels of the RAW colour image, first frame
                  "layout": 7}   start layout id (optional; `split` keeps demos of one layout on one side)
  lowdim.npz     eef_pos [T,3] m and eef_quat [T,4] xyzw: gripper tool point in the robot base frame
                 gripper_open [T]: 0 closed .. 1 fully open
                 act_pos [T,3] m and act_rot [T,3] rad (axis-angle): the commanded motion of this step, base frame
                 act_close [T]: 1 close, 0 open (the command, not the measured state)
                 K_left, K_wrist [3,3]: colour intrinsics in RealSense convention (pixel centres at whole numbers)
                 T_base_cam_left [4,4], T_base_cam_wrist [T,4,4]: camera -> robot base, OpenCV axes (+z forward, +y down)
  left.mp4, wrist.mp4                T colour frames, e.g. 640x480
  depth_left.npz, depth_wrist.npz    key "mm": uint16 [T,H,W], millimetres, ALIGNED to colour, 0 = no reading

Output under <out> (RUA_DATA=<out>):
  v1.0/target/atomic/<Task>/real/lerobot/   parquet, videos, meta      frames/<Task>/   (RUA_FRAMES=<out>/frames)
  labels/<Task>.jsonl  (--labels-dir)       depth/<Task>/episode_*.npz (--depth-dir)

    python -m policy.realarm convert --raw RAW --out OUT --tasks RealOpenDrawer RealMugToBin
    python -m policy.realarm check --out OUT --tasks RealOpenDrawer RealMugToBin     # reads it back as training does
    python -m policy.realarm split --out OUT --tasks ... --held 5       # OUT/splits/train.json (--episodes-json), held.json
    python -m policy.realarm openloop --out OUT --run RUN_DIR            # held-out action error of every ckpt_*.pt in RUN_DIR

Images: centre crop to a square, then 256x256 (colour averaged; depth takes the nearest reading, never a mix of two
surfaces). The base is the world frame. Actions are stored in simulator controller units: 1 = 5 cm or 0.5 rad per step;
the robot bridge multiplies by the same numbers. Only 3D targets come from clicks; a click with no depth nearby stops."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

SIZE, FPS = 256, 20
POS_UNIT_M, ROT_UNIT_RAD = 0.05, 0.5        # default_pandaomron.json output_max: metres, radians per unit input
FINGER_OPEN_M = 0.04                        # Panda finger joints: (+0.04, -0.04) open, (0, 0) closed
CAMS = ("left", "wrist")


def crop_K(K: np.ndarray, h: int, w: int, size: int = SIZE) -> np.ndarray:
    """RealSense intrinsics of an h x w image -> intrinsics of its centre square resized to `size`, in this repo's
    convention (pixel i covers [i, i+1), so its centre is i + 0.5; RealSense puts the centre at i)."""
    s = min(h, w)
    K = np.asarray(K, np.float64).copy()
    K[0, 2] += 0.5 - (w - s) // 2
    K[1, 2] += 0.5 - (h - s) // 2
    K[:2] *= size / s
    return K


def crop_resize(img: np.ndarray, depth: bool = False, size: int = SIZE) -> np.ndarray:
    import cv2
    h, w = img.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    img = img[y:y + s, x:x + s]
    if depth:
        i = ((np.arange(size) + 0.5) * s / size).astype(int)
        return img[np.ix_(i, i)]
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def lift_click(mm: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, u: float, v: float, win: int = 2) -> np.ndarray:
    """Raw-image pixel -> 3D point in the base frame: median depth of the valid readings in a 5x5 window."""
    h, w = mm.shape
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        raise ValueError(f"click ({u}, {v}) outside the {w}x{h} image")
    p = mm[max(0, vi - win):vi + win + 1, max(0, ui - win):ui + win + 1]
    p = p[p > 0]
    if len(p) < 5:
        raise ValueError(f"click ({u}, {v}): {len(p)} depth readings in the 5x5 window, need 5; click a nearby pixel")
    z = float(np.median(p)) / 1000.0
    K, T = np.asarray(K, float), np.asarray(T_base_cam, float)
    return T[:3, :3] @ np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]) + T[:3, 3]


def _pose_ok(name: str, T: np.ndarray) -> None:
    R = T[..., :3, :3]
    if not (np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-3) and np.all(np.linalg.det(R) > 0)
            and np.allclose(T[..., 3, :], [0, 0, 0, 1])):
        raise ValueError(f"{name} is not a rigid transform")


def read_episode(d: Path) -> dict:
    from policy.extract_frames import decode_video
    z = np.load(d / "lowdim.npz")
    e = {k: np.asarray(z[k], np.float64) for k in z.files}
    e["info"] = json.loads((d / "episode.json").read_text())
    T = len(e["eef_pos"])
    for k, n in (("eef_pos", 3), ("eef_quat", 4), ("act_pos", 3), ("act_rot", 3)):
        if e[k].shape != (T, n):
            raise ValueError(f"{d}: {k} is {e[k].shape}, want {(T, n)}")
    for k in ("gripper_open", "act_close"):
        if e[k].shape != (T,) or e[k].min() < 0 or e[k].max() > 1:
            raise ValueError(f"{d}: {k} must be [T] within 0..1")
    if not all(np.all(np.isfinite(v)) for k, v in e.items() if k != "info"):
        raise ValueError(f"{d}: lowdim.npz holds NaN or inf")
    if not np.allclose(np.linalg.norm(e["eef_quat"], axis=1), 1, atol=1e-2):
        raise ValueError(f"{d}: eef_quat is not normalized")
    e["T_base_cam_left"] = np.broadcast_to(e["T_base_cam_left"], (T, 4, 4))
    for c in CAMS:
        if e[f"T_base_cam_{c}"].shape != (T, 4, 4):
            raise ValueError(f"{d}: T_base_cam_{c} is {e[f'T_base_cam_{c}'].shape}, want {(T, 4, 4)}")
        _pose_ok(f"{d}: T_base_cam_{c}", e[f"T_base_cam_{c}"])
        e[f"rgb_{c}"] = decode_video(d / f"{c}.mp4")
        e[f"mm_{c}"] = np.load(d / f"depth_{c}.npz")["mm"]
        if e[f"mm_{c}"].dtype != np.uint16:
            raise ValueError(f"{d}: depth_{c} is {e[f'mm_{c}'].dtype}, want uint16 millimetres")
        if len(e[f"rgb_{c}"]) != T or e[f"mm_{c}"].shape != e[f"rgb_{c}"].shape[:3]:
            raise ValueError(f"{d}: {c} colour {e[f'rgb_{c}'].shape}, depth {e[f'mm_{c}'].shape}, low-dim {T} frames")
    return e


def state_action(e: dict) -> tuple[np.ndarray, np.ndarray]:
    """[T, 16] state (sim.STATE_KEYS) and [T, 12] action (sim.LEROBOT_ACTION)."""
    T = len(e["eef_pos"])
    q = e["eef_quat"] / np.linalg.norm(e["eef_quat"], axis=1, keepdims=True)
    f = e["gripper_open"][:, None] * FINGER_OPEN_M
    s = np.concatenate([np.zeros((T, 3)), np.tile([0., 0., 0., 1.], (T, 1)), e["eef_pos"], q, f, -f], 1)
    a = np.concatenate([np.zeros((T, 4)), -np.ones((T, 1)), e["act_pos"] / POS_UNIT_M, e["act_rot"] / ROT_UNIT_RAD,
                        np.where(e["act_close"] > 0.5, 1.0, -1.0)[:, None]], 1)
    if np.abs(a[:, 5:11]).max() > 1.0:
        raise ValueError(f"commanded motion up to {np.abs(a[:, 5:11]).max():.2f} controller units; the limit is 1 "
                         f"({POS_UNIT_M} m, {ROT_UNIT_RAD} rad per step). Are act_pos / act_rot per-step metres / radians?")
    return s, a


def label(task: str, ep: int, e: dict) -> dict:
    from rua_harness.command import Command, Ref, to_policy_text, validate
    i, pts = e["info"], {}
    for k in ("grasp", "place"):
        c = (i.get("clicks") or {}).get(k)
        pts[k] = None if c is None else lift_click(e[f"mm_{c[0]}"][0], e[f"K_{c[0]}"], e[f"T_base_cam_{c[0]}"][0], c[1], c[2])
    if pts["grasp"] is None or (i.get("target") and pts["place"] is None):
        raise ValueError(f"{task} ep {ep}: needs a grasp click, and a place click when a target is named")
    ref = lambda name, p: None if not name else Ref(name, None if p is None else [round(float(x), 5) for x in p])
    cmd = Command(skill=i["skill"], object=ref(i["object"], pts["grasp"]), target=ref(i.get("target"), pts["place"]),
                  source=i.get("source"))
    validate(cmd)
    out = {k: None if p is None else [round(float(x), 5) for x in p] for k, p in pts.items()}
    return {"episode": ep, "task": task, "method": "click", "grasp_world": out["grasp"], "place_world": out["place"],
            "command": {"skill": cmd.skill, "object": vars(cmd.object), "target": vars(cmd.target) if cmd.target else None,
                        "source": cmd.source, "direction": None, "max_seconds": cmd.max_seconds},
            "kv_text": to_policy_text(cmd), "lang": i["sentence"], "clicks": i["clicks"], "layout": i.get("layout"), "n_frames": len(e["eef_pos"])}


def write_mp4(path: Path, frames: np.ndarray, fps: int = FPS) -> None:
    import av
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.height, s.width, s.pix_fmt, s.options = *frames.shape[1:3], "yuv420p", {"crf": "12"}
        for fr in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def depth_arrays(e: dict) -> dict:
    """The arrays of one policy/rerender.py depth file."""
    from policy.rerender import GROUP, encode_group
    T = len(e["eef_pos"])
    out = {"cams": np.array(CAMS), "size": np.int64(SIZE), "n_frames": np.int64(T), "group": np.int64(GROUP),
           "T_world_base": np.tile(np.eye(4, dtype=np.float32), (T, 1, 1)), "poses_only": np.bool_(False)}
    for c in CAMS:
        mm = np.stack([crop_resize(m, depth=True) for m in e[f"mm_{c}"]])
        blobs = [encode_group(mm[i:i + GROUP]) for i in range(0, T, GROUP)]
        out[f"dz_{c}"] = np.frombuffer(b"".join(blobs), np.uint8)
        out[f"off_{c}"] = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64)
        out[f"K_{c}"] = crop_K(e[f"K_{c}"], *e[f"mm_{c}"].shape[1:])
        out[f"T_world_cam_{c}"] = e[f"T_base_cam_{c}"].astype(np.float32)
    return out


def convert_task(raw: Path, out: Path, task: str) -> dict:
    import pandas as pd
    from policy.extract_frames import extract_task, video_path
    from policy.rerender import episode_file, save_episode
    from policy.sim import CAMERAS
    eps = sorted(d for d in (Path(raw) / task).iterdir() if d.is_dir() and d.name.startswith("ep_"))
    if not eps:
        raise FileNotFoundError(f"no ep_* folders under {Path(raw) / task}")
    ds = Path(out) / "v1.0" / "target" / "atomic" / task / "real" / "lerobot"
    if ds.exists():
        raise FileExistsError(f"{ds} exists; convert into a new --out folder")
    (ds / "meta").mkdir(parents=True)
    texts, metas, labels, g, hw = [], [], [], 0, None
    for k, d in enumerate(eps):
        e = read_episode(d)
        try:
            s, a = state_action(e)
            labels.append(label(task, k, e))
        except ValueError as err:
            raise ValueError(f"{d}: {err}") from err
        T = len(s)
        hws = {e[f"mm_{c}"].shape[1:] for c in CAMS} | ({hw} if hw else set())
        if len(hws) != 1:
            raise ValueError(f"{d}: image sizes differ {hws}; record both cameras and every episode at one size")
        hw = hws.pop()
        if e["info"]["sentence"] not in texts:
            texts.append(e["info"]["sentence"])
        ti = texts.index(e["info"]["sentence"])
        f = ds / "data" / f"chunk-{k // 1000:03d}" / f"episode_{k:06d}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"observation.state": list(s), "action": list(a), "annotation.human.task_description": np.full(T, ti),
                      "timestamp": (np.arange(T) / FPS).astype(np.float32), "frame_index": np.arange(T),
                      "episode_index": np.full(T, k), "index": g + np.arange(T), "task_index": np.full(T, ti)}).to_parquet(f)
        for c in CAMS:
            write_mp4(video_path(ds, c, k), np.stack([crop_resize(x) for x in e[f"rgb_{c}"]]))
        save_episode(episode_file(Path(out) / "depth", task, k), depth_arrays(e))
        metas.append({"episode_index": k, "tasks": [e["info"]["sentence"]], "length": T, "source": d.name})
        g += T
    w = lambda p, rows: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text("".join(json.dumps(r) + "\n" for r in rows)))
    w(ds / "meta" / "episodes.jsonl", metas)
    w(ds / "meta" / "tasks.jsonl", [{"task_index": i, "task": t} for i, t in enumerate(texts)])
    w(Path(out) / "labels" / f"{task}.jsonl", labels)
    (ds / "meta" / "info.json").write_text(json.dumps(
        {"fps": FPS, "total_episodes": len(eps), "total_frames": g, "raw_hw": [int(x) for x in hw], "action_unit": {"pos_m": POS_UNIT_M, "rot_rad": ROT_UNIT_RAD},
         "video_keys": [f"observation.images.{CAMERAS[c]}" for c in CAMS], "written_by": "policy/realarm.py"}, indent=1))
    old = os.environ.get("RUA_DATA")
    os.environ["RUA_DATA"] = str(out)
    try:
        info = extract_task(task, list(CAMS), Path(out) / "frames")
    finally:
        os.environ.pop("RUA_DATA") if old is None else os.environ.update(RUA_DATA=old)
    bad = {c: v["mismatched_episodes"] for c, v in info["cams"].items() if v["n_mismatched"]}
    if bad:
        raise RuntimeError(f"{task}: video and low-dim lengths differ {bad}")
    return {"task": task, "episodes": len(eps), "frames": g, "sentences": texts}


def check_task(out: Path, task: str) -> dict:
    """Reads the converted task back the way training does. Click error: each target against the point map of its own
    camera at the clicked pixel, i.e. depth, intrinsics, crop and camera pose together."""
    os.environ.update(RUA_DATA=str(out), RUA_FRAMES=str(Path(out) / "frames"), RUA_DEPTH=str(Path(out) / "depth"))
    from policy.data import RoboCasaDataset
    from policy.label_commands import load_labels
    from policy.rerender import PointMapStore
    from policy.variants import CommandDataset
    ds = RoboCasaDataset([task], cams=CAMS)
    pmd = CommandDataset(ds, "points_3d_dist", labels_dir=Path(out) / "labels", point_noise_cm=0)
    pm, err, valid, tip = PointMapStore(), [], [], []
    h, w = json.loads((ds.tables[0]["dir"] / "meta" / "info.json").read_text())["raw_hw"]
    s = min(h, w)
    for lb in load_labels(task, Path(out) / "labels"):
        ep, tb = lb["episode"], ds.tables[0]
        for k in ("grasp", "place"):
            if lb[f"{k}_world"] is None:
                continue
            c, u, v = lb["clicks"][k]
            m = pm.point_map(task, ep, 0, cam=c, frame="base")
            i, j = int((v + 0.5 - (h - s) // 2) * SIZE / s), int((u + 0.5 - (w - s) // 2) * SIZE / s)
            if 0 <= i < SIZE and 0 <= j < SIZE:
                win = m[:, max(0, i - 2):i + 3, max(0, j - 2):j + 3].reshape(3, -1).T
                err.append(float(np.nanmin(np.linalg.norm(win - np.asarray(lb[f"{k}_world"]), axis=1))) * 100)
            else:
                err.append(float("nan"))           # clicked outside the square the policy sees
        valid += [float(np.isfinite(pm.point_map(task, ep, 0, cam=c)[0]).mean()) for c in CAMS]
        a, b = int(tb["starts"][ep]), int(tb["starts"][ep] + tb["lens"][ep])
        tip.append(float(np.linalg.norm(tb["states"][a:b, 7:10] - np.asarray(lb["grasp_world"]), axis=1).min()) * 100)
    x = pmd[len(pmd) // 2]
    assert x["images"].shape == (2, SIZE, SIZE, 3) and x["state"].shape == (16,) and x["actions"].shape == (16, 12)
    return {"task": task, "samples": len(ds), "clicks": len(err), "clicks_outside_crop": int(np.isnan(err).sum()),
            "click_err_cm_max": round(float(np.nanmax(err)), 2), "depth_valid_min": round(min(valid), 3),
            "gripper_to_grasp_target_cm_median": round(float(np.median(tip)), 1),
            "gripper_to_grasp_target_cm_max": round(float(np.max(tip)), 1), "texts": pmd.instructions() + ds.instructions()}


def split(out: Path, tasks: list[str], held: int = 5, seed: int = 0) -> dict:
    """At least `held` demos per task kept out of training, whole start layouts at a time (two demos of one layout look
    alike, so one of them in training would make the held-out error too good). Both policies use the same files."""
    from policy.label_commands import load_labels
    tr, he = {}, {}
    for t in tasks:
        by: dict = {}
        for lb in load_labels(t, Path(out) / "labels"):
            by.setdefault(("ep", lb["episode"]) if lb.get("layout") is None else ("layout", lb["layout"]), []).append(lb["episode"])
        keys, h = sorted(by, key=str), []
        for i in np.random.default_rng(seed).permutation(len(keys)):
            if len(h) >= held:
                break
            h += by[keys[i]]
        he[t] = sorted(h)
        tr[t] = sorted(e for v in by.values() for e in v if e not in set(h))
        if not tr[t]:
            raise ValueError(f"{t}: nothing left to train on")
    d = Path(out) / "splits"
    d.mkdir(parents=True, exist_ok=True)
    for n, x in (("train", tr), ("held", he)):
        if (d / f"{n}.json").exists():
            raise FileExistsError(f"{d / n}.json exists; both policies must share one split")
        (d / f"{n}.json").write_text(json.dumps(x, indent=1))
    return {"train": {k: len(v) for k, v in tr.items()}, "held": he}


def group_errors(pred: np.ndarray, true: np.ndarray, execute: int = 8) -> dict:
    """[N, 16, 12] raw actions -> mean errors over the executed steps: position (cm per step, 3D distance), rotation
    (degrees per step, norm of the axis-angle difference), share of steps with the right gripper command."""
    p, q = pred[:, :execute], true[:, :execute]
    return {"pos_err_cm": float(np.linalg.norm(p[..., 5:8] - q[..., 5:8], axis=-1).mean() * POS_UNIT_M * 100),
            "rot_err_deg": float(np.rad2deg(np.linalg.norm(p[..., 8:11] - q[..., 8:11], axis=-1).mean() * ROT_UNIT_RAD)),
            "gripper_right": float(((p[..., 11] > 0) == (q[..., 11] > 0)).mean())}


def openloop(out: Path, run: Path, device: str = "cuda", stride: int = 4) -> list[dict]:
    """Every checkpoint of a run against the held-out demos, one CSV row per checkpoint and task (<run>/openloop_held.csv). The
    policy gets what training gave it (its own images and command, no target noise) and acts as at test time (z0 = 0,
    one step). `mean_*`: the same errors for always playing the training demos' mean action."""
    import csv
    import torch
    os.environ.update(RUA_DATA=str(out), RUA_FRAMES=str(Path(out) / "frames"), RUA_DEPTH=str(Path(out) / "depth"))
    from policy.data import RoboCasaDataset, load_norm_stats, task_quantiles
    from policy.model import load_policy
    from policy.variants import CommandDataset, prep_images
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    if cfg["objective"] != "mse":
        raise ValueError(f"objective {cfg['objective']}: only mse policies act with z0 = 0")
    held = json.loads((Path(out) / "splits" / "held.json").read_text())
    if not cfg.get("episodes_json"):
        raise ValueError(f"{run} trained without --episodes-json: no demo is held out")
    train = json.loads(Path(cfg["episodes_json"]).read_text())
    for t in cfg["tasks"]:
        if set(train[t]) & set(held[t]):
            raise ValueError(f"{t}: episodes {sorted(set(train[t]) & set(held[t]))} are in training and held out")
    stats, rows = load_norm_stats(run / "norm_stats.json"), []
    data = {}
    for t in cfg["tasks"]:
        ds = RoboCasaDataset([t], cams=tuple(cfg["cams"]), norm_stats=stats, episodes={t: held[t]})
        d = ds if cfg["format"] == "sentence" else CommandDataset(ds, cfg["format"], labels_dir=Path(out) / "labels", point_noise_cm=0)
        tb = ds.tables[0]
        mean = np.concatenate([tb["actions"][tb["starts"][e]:tb["starts"][e] + tb["lens"][e]] for e in train[t]]).mean(0)
        data[t] = (d, ds, range(0, len(d), stride), mean)
    cks = sorted(run.glob("ckpt_???????.pt"))
    if not cks:
        raise FileNotFoundError(f"no ckpt_*.pt in {run}")
    for ck in cks:
        pol = load_policy(ck).to(device).eval()
        for t, (d, ds, idx, mean) in data.items():
            qa, P, Q = task_quantiles(stats, t)[1], [], []
            for i in idx:
                x = d[i]
                pol.set_instruction(x["text"])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    a = pol.act(prep_images(torch.as_tensor(x["images"])[None].to(device), size=SIZE),
                                torch.as_tensor(x["state"])[None].to(device), nfe=1, z0=torch.zeros(1, 16, 12, device=device))
                P.append(qa.unnormalize(a[0].float().cpu().numpy()))
                Q.append(ds.raw(i)["actions"])
            P, Q = np.stack(P), np.stack(Q)
            m = group_errors(np.broadcast_to(mean, Q.shape), Q)
            rows.append({"run": run.name, "format": cfg["format"], "step": int(ck.stem.split("_")[1]), "task": t, "demos": len(held[t]),
                         "samples": len(P), **{k: round(v, 4) for k, v in group_errors(P, Q).items()},
                         **{f"mean_{k}": round(v, 4) for k, v in m.items()}})
            print("HELD", json.dumps(rows[-1]), flush=True)
        del pol
    with open(run / "openloop_held.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["convert", "check", "split", "openloop"])
    ap.add_argument("--raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=[])
    ap.add_argument("--held", type=int, default=5)
    ap.add_argument("--run", help="openloop: a training run folder (ckpt_*.pt, config.json, norm_stats.json)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "openloop":
        openloop(out, Path(a.run), a.device)
    elif not a.tasks:
        ap.error("--tasks is needed")
    elif a.cmd == "split":
        print(json.dumps(split(out, a.tasks, a.held)))
    else:
        for t in a.tasks:
            print(json.dumps(convert_task(Path(a.raw), out, t) if a.cmd == "convert" else check_task(out, t)))


if __name__ == "__main__":
    main()
