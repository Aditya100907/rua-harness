"""Rule-based commander: the no-LLM control for the agent rows.

The command comes from rules, the point from SAM 3. Nothing is learned and no LLM is called:
  1. parse(): RoboCasa's instruction -> structured command (skill, object, target, source, direction, side),
     using the ATOMIC_SEEN templates in rua_harness/command.py and the instruction's own words
     ("Open the left drawer." -> skill open, object drawer, side left).
  2. SAM 3 (text prompt) segments the named object or part on the LEFT camera at 256 x 256 at reset;
     the grasp pixel is the mask centroid (snapped to the nearest mask pixel). Fixtures use part prompts
     ("drawer handle", "start button"). Pick-place also points at the target ("cabinet").
  3. The episode lifts the pixel to 3D with the left camera's depth (policy.commander.server.Episode) and
     runs ONE skill with the checkpoint's format: points_2d draws the point, kv_text sends
     to_policy_text(command), sentence sends the instruction verbatim.

Three steps, so the GPU is held only for the segmentation (a few minutes):
  frames   (CPU, dem env)   reset each seed, save the left RGB + metric depth + K (and, in a separate
                            grading-only file, the perfect point; never read by select/run)
  segment  (GPU, sam3 env)  run SAM 3 on every saved frame with the prompts of parse(); save masks
  select   (CPU)            masks + depth -> one pixel per reference (rules below)
  run      (CPU, dem env)   episodes with the selected pixels; checks the reset frame equals the saved one

    python -m policy.commander.rules frames  --task OpenDrawer --seeds 1000-1049 --out $D
    python -m policy.commander.rules segment --dir $D --url http://127.0.0.1:18299
    python -m policy.commander.rules select  --dir $D
    python -m policy.commander.rules run     --dir $D --task OpenDrawer --ckpt CKPT --seeds 1000-1049 --out X.csv

Simulator ground truth is used only for grading (grasp_err_cm in the CSV, frames/<seed>_grading.json).
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import time
from pathlib import Path

import numpy as np

CAM = "left"
IMG = 256


# ------------------------------------------------------------------ 1. instruction -> command

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().rstrip(".").strip())


def parse(instruction: str, task: str) -> dict:
    """Instruction -> {skill, object, target, source, direction, side, prompts}. Rules only.

    `prompts`: SAM 3 text prompts per reference, most specific first ({"object": [...], "target": [...]}).
    The object/target names follow the training template (ATOMIC_SEEN) so kv_text matches training;
    pick-place takes the object, source and target words from the instruction.
    """
    from rua_harness.command import ATOMIC_SEEN
    t = dict(ATOMIC_SEEN[task])
    s = _norm(instruction)
    out = {"skill": t["skill"], "object": t.get("object"), "target": t.get("target"), "source": t.get("source"),
           "direction": t.get("direction"), "side": None, "prompts": {}, "parsed": False}
    m = re.match(r"(?i)^pick the (.+?) from the (.+?) and place it (?:in|on|into|onto) the (.+)$", s)
    if m and t["skill"] == "pick_place":
        out.update(object=m.group(1).lower(), source=m.group(2).lower(), parsed=True)
        # the target word as written ("cabinet"); the template's longer form ("pan on stove") if it names it
        tgt = m.group(3).lower()
        out["target"] = t["target"] if t.get("target") and tgt in t["target"] else tgt
        out["prompts"] = {"object": [out["object"]], "target": [tgt]}
        return out
    m = re.match(r"(?i)^(open|close) the (?:(left|right) )?(drawer)$", s)
    if m:
        out.update(skill=m.group(1).lower(), object="drawer", side=(m.group(2) or "").lower() or None, parsed=True)
        out["prompts"] = {"object": ["drawer handle", "handle"]}
        return out
    m = re.match(r"(?i)^press the (start|stop) button on the (microwave)$", s)
    if m:
        part, fx = m.group(1).lower(), m.group(2).lower()
        out.update(skill="press", object=f"{fx} {part} button", parsed=True)
        out["prompts"] = {"object": [f"{part} button", "button"], "fixture": [fx]}
        return out
    # not one of the smoke-task patterns: keep the template, prompt with its object name
    if out["object"]:
        out["prompts"]["object"] = [out["object"]]
    if out["target"] and t["skill"] in ("pick_place", "insert"):
        out["prompts"]["target"] = [out["target"]]
    return out


def to_command(p: dict, uv: dict) -> dict:
    """Parsed command + selected pixels -> Episode.run_skill command (TOOL_SCHEMA form)."""
    from rua_harness.command import SKILLS
    req, opt = SKILLS[p["skill"]]
    cmd = {"skill": p["skill"]}
    for k in ("object", "target"):
        if p.get(k) and k in req + opt:
            cmd[k] = {"name": p[k]}
            if uv.get(k) is not None:
                cmd[k].update(camera=CAM, uv=[int(uv[k][0]), int(uv[k][1])])
    for k in ("source", "direction"):
        if p.get(k) and k in req + opt:
            cmd[k] = p[k]
    return cmd


# ------------------------------------------------------------------ 2. reset frames (CPU)

def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def reset_env(task: str, seed: int):
    """The env exactly as policy.commander.server.Episode builds it (same cams, size, depth, rng)."""
    from policy import paths, sim
    env = sim.make_env(paths.task_dir(task), cams=["left", "right", "wrist"], size=IMG, depth=True)
    env.rng = np.random.default_rng(seed)
    obs = env.reset()
    return env, obs


def left_view(env, obs):
    from policy.commander.server import CAM_NAMES
    from simlib.camera import views
    return views(env, obs, [CAM_NAMES[CAM]])[CAM_NAMES[CAM]]


def cmd_frames(a):
    from PIL import Image
    from policy.commands_gt import perfect_command
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in parse_seeds(a.seeds):
        stem = out / f"{a.task}_{seed}"
        if (stem.parent / (stem.name + "_frame.npz")).exists():
            continue
        env, obs = reset_env(a.task, seed)
        v = left_view(env, obs)
        lang = env.get_ep_meta().get("lang", "")
        Image.fromarray(v.rgb).save(str(stem) + "_left.png")
        np.savez_compressed(str(stem) + "_frame.npz", rgb=v.rgb, depth=v.depth.astype(np.float32), K=v.K,
                            T_world_cam=v.T_world_cam)
        (stem.parent / (stem.name + "_meta.json")).write_text(json.dumps(
            {"task": a.task, "seed": seed, "lang": lang, "parsed": parse(lang, a.task)}))
        # grading only: the perfect command's points and text (select/run never open this file)
        pc = perfect_command(env, a.task)
        g = {"kv_text": pc["kv_text"]}
        for k in ("grasp_world", "place_world"):
            if pc[k] is not None:
                uvp, z = v.world_to_pixel(pc[k])
                g[k], g[k.replace("world", "uv")], g[k.replace("world", "z")] = \
                    [float(x) for x in pc[k]], [float(x) for x in uvp], float(z)
        (stem.parent / (stem.name + "_grading.json")).write_text(json.dumps(g))
        env.close()
        print("frame", a.task, seed, lang, flush=True)


# ------------------------------------------------------------------ 3. SAM 3 (GPU, sam3 env: stdlib, numpy, PIL)

def _post(url, path, body, timeout=120.0):
    import urllib.request
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# segmented too, so selection rules can be compared on the tuning seeds without another GPU run
EXTRA_PROMPTS = {
    "OpenDrawer": ("drawer", "drawer handle", "handle", "cabinet handle"),
    "TurnOnMicrowave": ("microwave", "button", "start button", "microwave button", "control panel", "keypad"),
    "PickPlaceCounterToCabinet": ("cabinet", "upper cabinet", "open cabinet", "cabinet shelf", "object on counter"),
}


def cmd_segment(a):
    from PIL import Image
    d = Path(a.dir)
    for meta_f in sorted(d.glob("*_meta.json")):
        stem = str(meta_f)[: -len("_meta.json")]
        out_f = Path(stem + "_masks.npz")
        if out_f.exists():
            continue
        meta = json.loads(meta_f.read_text())
        png = Path(stem + "_left.png").read_bytes()
        up = _post(a.url, "/image", {"png_b64": base64.b64encode(png).decode()})
        arrays, info = {}, {}
        prompts = sorted({p for ps in meta["parsed"]["prompts"].values() for p in ps}
                         | set(EXTRA_PROMPTS.get(meta["task"], ())))
        for text in prompts:
            r = _post(a.url, "/segment", {"image_id": up["image_id"], "text": text, "max_masks": a.max_masks})
            if "error" in r:
                info[text] = {"error": r["error"]}
                continue
            ms = []
            for k, m in enumerate(r["masks"]):
                mk = np.asarray(Image.open(io.BytesIO(base64.b64decode(m["png_b64"]))).convert("L")) > 0
                arrays[f"{text}|{k}"] = np.packbits(mk)
                ms.append({"score": float(m["score"]), "box": m["box"], "area": int(m["area"])})
            info[text] = {"masks": ms, "ms": r.get("ms")}
        np.savez_compressed(out_f, **arrays)
        Path(stem + "_masks.json").write_text(json.dumps(info))
        print("segment", Path(stem).name, {t: len(v.get("masks", [])) for t, v in info.items()}, flush=True)


# ------------------------------------------------------------------ 4. select one pixel per reference (CPU)

def _load_masks(stem: str) -> dict[str, list[tuple[float, np.ndarray]]]:
    info = json.loads(Path(stem + "_masks.json").read_text())
    z = np.load(stem + "_masks.npz")
    out = {}
    for text, v in info.items():
        out[text] = [(m["score"], np.unpackbits(z[f"{text}|{k}"])[: IMG * IMG].reshape(IMG, IMG).astype(bool))
                     for k, m in enumerate(v.get("masks", []))]
    return out


def centroid_pixel(mask: np.ndarray) -> list[int]:
    """Mask centroid, moved to the nearest mask pixel (a centroid of a non-convex mask can fall off it)."""
    vs, us = np.nonzero(mask)
    cu, cv = us.mean(), vs.mean()
    k = int(np.argmin((us - cu) ** 2 + (vs - cv) ** 2))
    return [int(us[k]), int(vs[k])]


def cam_to_base(uv, depth, K) -> np.ndarray:
    """Left-camera pixel + metric depth -> robot base frame (x forward, y left, z up). The left camera is
    fixed on the base (policy.variants.CAM_IN_BASE), so this needs no simulator state."""
    from scipy.spatial.transform import Rotation as R
    from policy.variants import CAM_IN_BASE
    u, v = int(uv[0]), int(uv[1])
    z = float(depth[v, u])
    pc = np.array([(u + 0.5 - K[0, 2]) * z / K[0, 0], (v + 0.5 - K[1, 2]) * z / K[1, 1], z])
    t, q = CAM_IN_BASE[CAM]
    return R.from_quat(q).apply(pc) + np.asarray(t)


MIN_SCORE = 0.3


def select(parsed: dict, masks: dict, depth: np.ndarray, K: np.ndarray) -> dict:
    """Rules (no ground truth): returns {"object": uv | None, "target": uv | None, "why": {...}}."""
    out, why = {}, {}
    for ref, prompts in parsed["prompts"].items():
        if ref not in ("object", "target"):
            continue
        cands, used = [], None
        for p in prompts:                                     # first prompt with a confident mask
            cands = [(s, m) for s, m in masks.get(p, []) if s >= MIN_SCORE and m.any()]
            if cands:
                used = p
                break
        if not cands:                                         # nothing confident: best mask of any prompt
            allm = [(s, m, p) for p in prompts for s, m in masks.get(p, []) if m.any()]
            if not allm:
                out[ref], why[ref] = None, "no mask"
                continue
            s, m, used = max(allm, key=lambda x: x[0])
            cands = [(s, m)]
        if ref == "object" and parsed["skill"] in ("open", "close") and parsed["object"] == "drawer":
            # drawer handles: the robot was placed 10 cm to the side of the target drawer, so the target
            # handle lies on the instruction's side of the base (left: y > 0) and is the nearest such one
            pts = [(s, m, cam_to_base(centroid_pixel(m), depth, K)) for s, m in cands]
            side = parsed.get("side")
            sgn = {"left": 1, "right": -1}.get(side, 0)
            def cost(x):
                p = x[2]
                lat = sgn * p[1]
                return np.hypot(p[0], p[1]) + (0.5 if sgn and lat < 0 else 0.0)
            s, m, p = min(pts, key=cost)
            why[ref] = f"{used}: {len(cands)} masks, nearest on side {side} at base {np.round(p, 2).tolist()}"
        elif ref == "object" and "fixture" in parsed["prompts"]:
            # a part on a fixture: keep part masks inside the fixture's best mask, then the best score
            fx = [(s_, m_) for p in parsed["prompts"]["fixture"] for s_, m_ in masks.get(p, []) if m_.any()]
            inside = cands
            if fx:
                box = max(fx, key=lambda x: x[0])[1]
                inside = [(s_, m_) for s_, m_ in cands if (m_ & box).sum() >= 0.5 * m_.sum()] or cands
            s, m = max(inside, key=lambda x: x[0])
            why[ref] = f"{used}: {len(cands)} masks, {len(inside)} inside the fixture, score {s:.2f}"
        else:
            s, m = max(cands, key=lambda x: x[0])
            why[ref] = f"{used}: best of {len(cands)}, score {s:.2f}"
        out[ref] = centroid_pixel(m)
    out["why"] = why
    return out


def cmd_select(a):
    d = Path(a.dir)
    rows = []
    for meta_f in sorted(d.glob("*_meta.json")):
        stem = str(meta_f)[: -len("_meta.json")]
        if not Path(stem + "_masks.json").exists():
            continue
        meta = json.loads(meta_f.read_text())
        fr = np.load(stem + "_frame.npz")
        sel = select(meta["parsed"], _load_masks(stem), fr["depth"], fr["K"])
        Path(stem + "_select.json").write_text(json.dumps(sel))
        if a.grade:      # tuning seeds only: pixel distance to the perfect point (grading file)
            g = json.loads(Path(stem + "_grading.json").read_text())
            for ref, key in (("object", "grasp_uv"), ("target", "place_uv")):
                if sel.get(ref) is not None and key in g:
                    rows.append((meta["task"], ref, float(np.hypot(*(np.asarray(sel[ref]) - g[key])))))
        print(Path(stem).name, sel, flush=True)
    if rows:
        for task in sorted({r[0] for r in rows}):
            for ref in ("object", "target"):
                e = [r[2] for r in rows if r[0] == task and r[1] == ref]
                if e:
                    print(f"GRADE {task} {ref}: n={len(e)} median {np.median(e):.1f} px, <=10 px {np.mean(np.array(e) <= 10):.0%}")


# ------------------------------------------------------------------ 5. episodes (CPU)

COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "robot_seconds", "n_skill", "grasp_err_cm",
        "place_err_cm", "llm_seconds", "grasp_err_cm_all", "place_err_cm_all", "agent_status", "model", "coords",
        "img_size", "instruction", "sent_text", "sentence", "snap", "snapped_to_target",
        "kv_text_matches_perfect", "frame_diff", "select_why"]


def run_one(task, seed, ckpt, d: Path, epdir: Path) -> dict:
    from policy.commander.server import Episode
    stem = str(d / f"{task}_{seed}")
    meta = json.loads(Path(stem + "_meta.json").read_text())
    sel = json.loads(Path(stem + "_select.json").read_text())
    fr = np.load(stem + "_frame.npz")
    t0 = time.time()
    ep = Episode(task, seed, ckpt, epdir)
    ep.look({})
    diff = float(np.abs(ep.views[CAM].rgb.astype(np.int16) - fr["rgb"].astype(np.int16)).mean())
    parsed = parse(ep.lang, task)               # from the live episode's instruction
    if ep.lang != meta["lang"]:
        diff = 999.0
    cmd = to_command(parsed, sel if diff < 1.0 else {})   # frame mismatch: no point (logged)
    cmd["max_seconds"] = ep.horizon / 20
    cmd["sentence"] = ep.lang                    # sentence checkpoints get the instruction verbatim
    r = ep.run_skill(cmd)
    ep.finish({})
    fin = ep.final({})
    (epdir / "final.json").write_text(json.dumps({**fin, "command": cmd, "select": sel, "frame_diff": diff},
                                                 indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    ep.env.close()
    g = json.loads(Path(stem + "_grading.json").read_text())
    log = fin["log"][0] if fin["log"] else {}
    return {"success": fin["success"], "seconds": round(time.time() - t0, 1), "llm_calls": 0, "input_tokens": 0,
            "output_tokens": 0, "cost_usd": 0, "llm_seconds": 0, "robot_seconds": fin["robot_seconds"],
            "n_skill": fin["n_skill"], "grasp_err_cm": log.get("grasp_err_cm", ""),
            "place_err_cm": log.get("place_err_cm", ""), "grasp_err_cm_all": log.get("grasp_err_cm", ""),
            "place_err_cm_all": log.get("place_err_cm", ""), "agent_status": r.get("status", r.get("error", "")),
            "instruction": ep.lang, "sent_text": log.get("sent_text", ""), "sentence": log.get("sentence", ""),
            "snap": 0, "snapped_to_target": "", "kv_text_matches_perfect": int(log.get("sent_text") == g["kv_text"]),
            "frame_diff": round(diff, 3), "select_why": json.dumps(sel.get("why", {}))}


def cmd_run(a):
    from policy import paths
    ck = Path(a.ckpt)
    fmt = json.loads((ck.parent / "config.json").read_text()).get("format", "sentence")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if new:
        w.writeheader()
    commit = paths.code_commit()
    seeds = parse_seeds(a.seeds)
    root = Path(a.epdir)
    for i, seed in enumerate(seeds):
        if i % a.nshards != a.shard:
            continue
        import torch
        torch.manual_seed(seed)
        r = run_one(a.task, seed, str(ck), Path(a.dir), root / f"{a.task}_{seed}")
        row = dict(task=a.task, episode=seed - a.seed0, seed=seed, code_commit=commit, format=fmt,
                   checkpoint_step=ck.stem.split("_")[-1].lstrip("0") or "0", run_id=ck.parent.name,
                   model="rules+sam3", coords="pixel", img_size=IMG, **r)
        w.writerow(row)
        f.flush()
        print(json.dumps({k: row[k] for k in ("task", "seed", "success", "grasp_err_cm", "place_err_cm",
                                               "sent_text", "frame_diff")}), flush=True)
    f.close()


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("frames"); p.add_argument("--task", required=True); p.add_argument("--seeds", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("segment"); p.add_argument("--dir", required=True); p.add_argument("--url", required=True)
    p.add_argument("--max-masks", type=int, default=16)
    p = sp.add_parser("select"); p.add_argument("--dir", required=True)
    p.add_argument("--grade", action="store_true", help="tuning seeds only: compare to the perfect pixel")
    p = sp.add_parser("run"); p.add_argument("--dir", required=True); p.add_argument("--task", required=True)
    p.add_argument("--ckpt", required=True); p.add_argument("--seeds", required=True)
    p.add_argument("--seed0", type=int, default=1000); p.add_argument("--out", required=True)
    p.add_argument("--epdir", required=True); p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    {"frames": cmd_frames, "segment": cmd_segment, "select": cmd_select, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
