"""Training loss per task (and per primitive piece) of mse checkpoints, on the same fixed frames (T2c trace, Dec 20).

Rebuilds each checkpoint's training set as train.py did (config.json: tasks, episodes, labels, depth, primitives) and
averages forward_loss over `--n` frames per task drawn with a fixed seed. Used to find which tasks make a run's
training loss high. Point noise and the network's own noise make single numbers noisy: compare checkpoints on the
same frames.

    python -m policy.task_loss_probe --ckpts A.pt B.pt --n 256
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def build_ds(cfg: dict):
    from policy.data import RoboCasaDataset, load_norm_stats
    from policy.model import wrap_dataset
    if cfg.get("depth_dir"):
        os.environ["RUA_DEPTH"] = cfg["depth_dir"]
    episodes = json.loads(Path(cfg["episodes_json"]).read_text()) if cfg.get("episodes_json") else None
    if cfg.get("primitives_dir"):          # same rule as train.py
        from policy.primitives import train_episodes
        pe = train_episodes(cfg["tasks"], Path(cfg["primitives_dir"]), cfg["prim_holdout"])
        episodes = {t: [e for e in pe[t] if episodes is None or e in set(episodes.get(t, pe[t]))]
                    for t in cfg["tasks"]} | {k: v for k, v in (episodes or {}).items() if k not in pe}
    stats = load_norm_stats(Path(cfg["_dir"]) / "norm_stats.json")
    ds = RoboCasaDataset(cfg["tasks"], cams=tuple(cfg["cams"]), norm_stats=stats, episodes=episodes,
                         clip=cfg.get("clip_norm", 0), quantiles=cfg.get("quantiles"))
    return wrap_dataset(ds, argparse.Namespace(**cfg))


def probe(ck: str, n: int, bs: int, dev: str) -> dict:
    from policy.data import collate
    from policy.model import forward_loss, load_policy
    cfg = json.loads((Path(ck).parent / "config.json").read_text())
    cfg["_dir"] = str(Path(ck).parent)
    ds = build_ds(cfg)
    pol = load_policy(ck).to(dev).eval()
    index = ds.base.index                     # rows: task, episode, frame, global frame
    prims = getattr(ds, "prims", None)
    groups = defaultdict(list)                # (task, piece) -> sample ids; piece "whole" when uncut
    for i, (ti, ep, t, _) in enumerate(index):
        piece = ds._segment(int(ti), int(ep), int(t))["name"] if prims is not None else "whole"
        groups[(cfg["tasks"][int(ti)], piece)].append(i)
    out = {}
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    for (task, piece), idx in sorted(groups.items()):
        pick = rng.choice(idx, min(n, len(idx)), replace=False)
        losses = []
        for k in range(0, len(pick), bs):
            batch = collate([ds[int(i)] for i in pick[k:k + bs]])
            with torch.no_grad():
                loss, _ = forward_loss(pol, batch, dev, False, objective=cfg.get("objective", "mse"))
            losses.append(float(loss))
        out[f"{task}/{piece}"] = round(float(np.mean(losses)), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    for ck in a.ckpts:
        print(ck, json.dumps(probe(ck, a.n, a.bs, a.device)), flush=True)


if __name__ == "__main__":
    main()
