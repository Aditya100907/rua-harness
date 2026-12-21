"""Pointer track look (Dec 20): what does the pointer point at? For each task and seed, the reset images of all three
cameras with the pointer's pixel per camera (red; the camera it trusts is boxed) and the label point projected (green),
for the grasp role and, on pick tasks, the place role. Same reset and command as policy/eval_pointer.py.
Ground truth is drawn for grading only.

    python -m policy.pointer_look --ckpt CKPT --pointer POINTER --tasks SlideDishwasherRack --seeds 1000 1001 --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from policy import paths, sim

CAMS = ("left", "right", "wrist")


def mark(d: ImageDraw.ImageDraw, uv, color, r=5, box=False):
    u, v = uv
    d.ellipse([u - r, v - r, u + r, v + r], outline=color, width=2)
    d.line([u - r - 3, v, u + r + 3, v], fill=color)
    d.line([u, v - r - 3, u, v + r + 3], fill=color)
    if box:
        d.rectangle([u - 9, v - 9, u + 9, v + 9], outline=color, width=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the policy checkpoint (only for the command, as eval_pointer)")
    ap.add_argument("--pointer", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", default="kv_text", choices=["kv_text", "lang"],
                    help="pointer query: the command's kv_text (Table 1) or the episode sentence (lang)")
    a = ap.parse_args()
    import torch
    from policy.eval import PolicyRunner
    from policy.pointer import Pointer, choose_camera
    from simlib.camera import views
    runner = PolicyRunner(a.ckpt, device="cpu")
    pointer = Pointer(a.pointer, device="cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "look.jsonl", "a")
    for task in a.tasks:
        env = sim.make_env(paths.task_dir(task), cams=list(CAMS), size=256, depth=True)
        for seed in a.seeds:
            torch.manual_seed(seed)
            env.rng = np.random.default_rng(seed)
            obs0 = env.reset()
            instr = env.get_ep_meta().get("lang", "")
            runner.set_task(task, instr, env=env, rng=np.random.default_rng(seed + 7))
            cmd = runner.cmd
            v = views(env, obs0, [sim.CAMERAS[c] for c in CAMS])
            v = {c: v[sim.CAMERAS[c]] for c in CAMS}
            qtext = cmd["kv_text"] if a.text == "kv_text" else instr
            rows, rec = [], {"task": task, "seed": seed, "text": qtext, "query": a.text, "instr": instr}
            for key, role, k in (("grasp_world", "grasp", 0), ("place_world", "place", 1)):
                if not cmd["has"][k]:
                    continue
                pred = pointer.point({c: v[c].rgb for c in CAMS}, qtext, role)
                best = choose_camera(pred, CAMS)
                true = np.asarray(cmd[key], float)
                tiles = []
                for c in CAMS:
                    im = Image.fromarray(np.ascontiguousarray(v[c].rgb)).convert("RGB")
                    d = ImageDraw.Draw(im)
                    tu, tz = v[c].world_to_pixel(true)
                    tu = np.asarray(tu, float)
                    if tz > 0 and np.all(np.isfinite(tu)) and np.all((tu >= 0) & (tu < 256)):
                        mark(d, tu, (0, 255, 0))
                    p = pred[c]
                    mark(d, (p["u"], p["v"]), (255, 0, 0), box=(c == best))
                    d.rectangle([0, 0, 255, 13], fill=(0, 0, 0))
                    d.text((2, 1), f"{role} {c} vis {p['vis']:.2f} peak {p['peak']:.2f}" + (" *" if c == best else ""),
                           fill=(255, 255, 0))
                    tiles.append(im)
                    rec[f"{role}_{c}"] = {"uv": [round(p["u"], 1), round(p["v"], 1)], "vis": round(p["vis"], 3),
                                          "peak": round(p["peak"], 3), "true_uv": [round(float(x), 1) for x in tu]}
                    # lift check: the pointed pixel lifted with this camera's depth, and (occlusion) the depth seen at
                    # the label's own pixel against the label's distance along the camera axis
                    pu, pv = int(round(np.clip(p["u"], 0, 255))), int(round(np.clip(p["v"], 0, 255)))
                    dd = float(v[c].depth[pv, pu])
                    if np.isfinite(dd) and dd > 0:
                        lp = np.asarray(v[c].pixel_to_world([pu, pv]), float).reshape(3)
                        rec[f"{role}_{c}"]["lift_err_cm"] = round(100 * float(np.linalg.norm(lp - true)), 1)
                    # candidate lift fixes, from the same frame: window median depth (5x5, 9x9) and the nearest
                    # valid surface in a 9x9 window (smallest depth = first surface along the ray), each lifted at
                    # the pointed pixel by scaling the pixel's own ray to that depth
                    if np.isfinite(dd) and dd > 0:
                        from simlib.camera import pixel_to_world as _p2w
                        for name, half, fn in (("med5", 2, np.median), ("med9", 4, np.median), ("near9", 4, np.min)):
                            w = v[c].depth[max(pv - half, 0):pv + half + 1, max(pu - half, 0):pu + half + 1]
                            w = w[np.isfinite(w) & (w > 0)]
                            if w.size:
                                q = np.asarray(_p2w([pu, pv], float(fn(w)), v[c].K, v[c].T_world_cam), float).reshape(3)
                                rec[f"{role}_{c}"][f"lift_{name}_cm"] = round(100 * float(np.linalg.norm(q - true)), 1)
                                rec[f"{role}_{c}"][f"depth_{name}"] = round(float(fn(w)), 4)
                    rec[f"{role}_{c}"]["true_cam_z"] = round(float(tz), 3)
                    if tz > 0 and np.all(np.isfinite(tu)) and np.all((tu >= 0) & (tu < 256)):
                        tu_i = min(int(round(tu[0])), 255), min(int(round(tu[1])), 255)
                        rec[f"{role}_{c}"]["depth_at_true_px"] = round(float(v[c].depth[tu_i[1], tu_i[0]]), 3)
                rec[f"{role}_best"] = best
                # research 407 candidate: two-camera triangulation (left x right rays through the pointer's pixels,
                # midpoint of closest approach; camera poses only, no depth)
                from simlib.camera import pixel_to_world as _p2w
                o_, d_ = [], []
                for c in ("left", "right"):
                    o = np.asarray(v[c].T_world_cam, float)[:3, 3]
                    q = np.asarray(_p2w([pred[c]["u"], pred[c]["v"]], 1.0, v[c].K, v[c].T_world_cam), float).reshape(3)
                    o_.append(o)
                    d_.append((q - o) / np.linalg.norm(q - o))
                w0 = o_[0] - o_[1]
                b_, d1, e1, e2 = float(d_[0] @ d_[1]), float(d_[0] @ w0), float(d_[1] @ w0), 1.0 - float(d_[0] @ d_[1]) ** 2
                if e2 > 1e-6:
                    s1 = (b_ * e1 - d1) / e2
                    s2 = (e1 - b_ * d1) / e2
                    p1, p2 = o_[0] + s1 * d_[0], o_[1] + s2 * d_[1]
                    tri = (p1 + p2) / 2
                    rec[f"{role}_tri"] = {"err_cm": round(100 * float(np.linalg.norm(tri - true)), 1),
                                          "gap_cm": round(100 * float(np.linalg.norm(p1 - p2)), 1),
                                          "front": bool(s1 > 0 and s2 > 0),
                                          "conf_l": round(pred["left"]["vis"] * pred["left"]["peak"], 3),
                                          "conf_r": round(pred["right"]["vis"] * pred["right"]["peak"], 3)}
                rows.append(tiles)
            sheet = Image.new("RGB", (256 * 3, 256 * len(rows)))
            for r, tiles in enumerate(rows):
                for c, t in enumerate(tiles):
                    sheet.paste(t, (256 * c, 256 * r))
            ImageDraw.Draw(sheet).text((4, 256 * len(rows) - 12), f"{task} seed {seed}: {cmd['kv_text'][:90]}",
                                       fill=(255, 255, 255))
            sheet.save(out / f"{task}_seed{seed}.jpg", quality=90)
            log.write(json.dumps(rec) + "\n"); log.flush()
        env.close()


if __name__ == "__main__":
    main()
