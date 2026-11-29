"""Open-loop action error of a points_2d checkpoint on its training frames, with the dot drawn from
different label sets (Nov 29 fsc_points_2d check, docs/research_journal.md).

For N random training frames per task: the frame's images with the dot drawn exactly as in training
(CommandDataset, point noise off), the checkpoint's action chunk, and the arm MAE over the executed 8 steps
against the recorded chunk. Label sets: any number of label folders, plus "none" (no dot, same text).
If a checkpoint's error barely changes when the dot moves or disappears, it does not use the dot.

    python -m policy.openloop_labels --ckpt CKPT --labels $SCR/labels $SCR/labels_center none --n 150
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--labels", nargs="+", required=True, help="label folders, 'none' for no dot, 'blank' for black images, 'other' for another episode's images")
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from dem import preprocess_images
    from policy.data import RoboCasaDataset, load_norm_stats, task_quantiles
    from policy.model import load_policy
    from policy.variants import CommandDataset
    ck = Path(a.ckpt)
    cfg = json.loads((ck.parent / "config.json").read_text())
    stats = load_norm_stats(ck.parent / "norm_stats.json")
    eps = json.loads(Path(cfg["episodes_json"]).read_text()) if cfg.get("episodes_json") else None
    pol = load_policy(str(ck)).to(a.device).eval()
    out = {"ckpt": str(ck), "labels_trained": cfg.get("labels_dir"), "rows": []}
    for task in a.tasks or cfg["tasks"]:
        base = RoboCasaDataset([task], cams=tuple(cfg["cams"]), norm_stats=stats,
                               episodes={task: eps[task]} if eps else None)
        _, qa = task_quantiles(stats, task)
        idx = np.random.default_rng(0).choice(len(base), min(a.n, len(base)), replace=False)
        for lab in a.labels:
            if lab in ("none", "blank", "other"):
                ds = CommandDataset(base, "points_2d", labels_dir=cfg.get("labels_dir"), point_noise_cm=0.0)
            else:
                ds = CommandDataset(base, "points_2d", labels_dir=lab, point_noise_cm=0.0,
                                    mark_radius=int(cfg.get("mark_radius", 4) or 4))
            errs = []
            torch.manual_seed(0)
            for i in idx:
                s = ds[int(i)]
                if lab == "none":
                    s["images"] = base[int(i)]["images"]
                elif lab == "blank":
                    s["images"] = np.zeros_like(s["images"])
                elif lab == "other":            # images of a frame from elsewhere in the dataset, same state and text
                    s["images"] = base[int(idx[(list(idx).index(i) + len(idx) // 2) % len(idx)])]["images"]
                true = base.raw(int(i))["actions"]
                img = preprocess_images(s["images"], size=256, device=a.device)[None]
                st = torch.as_tensor(s["state"], device=a.device)[None]
                pol.set_instruction(s["text"])
                with torch.no_grad():
                    pred = pol.act(img, st, nfe=1, z0=torch.zeros(1, 16, 12))[0].float().cpu().numpy()
                errs.append(np.abs(qa.unnormalize(pred) - true)[:8, 5:11].mean())
            row = {"task": task, "labels": lab, "n": len(errs), "arm_mae_first8": round(float(np.mean(errs)), 4)}
            out["rows"].append(row)
            print("OPENLOOP_LABELS", json.dumps({"ckpt": ck.parent.name, **row}), flush=True)
    print("OPENLOOP_LABELS_DONE", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
