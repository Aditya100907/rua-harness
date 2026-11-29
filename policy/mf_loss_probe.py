"""Does our MeanFlow training loss rank a good model above a bad one? (Nov 29, MeanFlow ladder)

For each checkpoint, on the same training frames and the same (r, t, eps) draws (fixed seeds), print:
  mf_loss      DEM's adaptive-weighted MeanFlow loss (what train.py minimizes, dispersive term off)
  raw_mse      unweighted error against the MeanFlow target (the target depends on the network's own JVP)
  fm_err[bin]  error of u(z_t, t, t) against the true velocity eps - x, by t bin (network-independent target)
  onestep_err  ||(eps - u(eps, 0, 1)) - x||^2, the one-step sample's error in normalized action space
  zero_base    ||x||^2, the error of always predicting the mean (normalized space is z-scored)
with DEM's logit-normal sampler and with the shift4 sampler (policy/model.py). Each checkpoint uses its own
cameras and norm_stats.json, so normalized spaces differ a little between checkpoints; compare each row with
its own zero_base.

    python -m policy.mf_loss_probe --ckpts A.pt B.pt --tasks OpenDrawer TurnOnMicrowave --batches 8 --bs 32
"""
from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import numpy as np
import torch


def batch_of(ds, idx):
    from policy.data import collate
    return collate([ds[int(i)] for i in idx])


def probe(ck: str, tasks, n_batches: int, bs: int, device: str) -> dict:
    from dem import preprocess_images
    from policy.data import RoboCasaDataset, load_norm_stats
    from policy.model import load_policy, shifted_sample_rt
    ck = Path(ck)
    cfg = json.loads((ck.parent / "config.json").read_text())
    stats = load_norm_stats(ck.parent / "norm_stats.json")
    pol = load_policy(str(ck)).to(device).eval()
    obj = pol.objective
    obj.disp_w = 0.0
    ds = RoboCasaDataset(list(tasks), cams=tuple(cfg.get("cams", ["left", "right"])), norm_stats=stats)
    rng = np.random.default_rng(0)
    out = {"ckpt": str(ck), "cams": cfg.get("cams"), "n": n_batches * bs}
    acc: dict[str, list] = {}
    logit_rt = obj.sample_rt
    for b in range(n_batches):
        idx = rng.choice(len(ds), bs, replace=False)
        batch = batch_of(ds, idx)
        images = preprocess_images(batch["images"].to(device), size=256)
        with torch.no_grad():
            vis = pol.encode_vision(images).float()
            tok, mask = pol.encode_language(batch["text"])
            cond = pol.build_cond(vis, tok, mask, batch["state"].to(device))
            x = pol.action_norm.normalize(batch["actions"].to(device).float())
        for name, fn in (("logit", logit_rt), ("shift4", types.MethodType(shifted_sample_rt, obj))):
            obj.sample_rt = fn
            torch.manual_seed(1000 + b)
            loss, aux = obj.loss(pol.head, x, cond)        # JVP needs no grad graph kept
            acc.setdefault(f"mf_loss_{name}", []).append(float(loss.detach()))
            acc.setdefault(f"raw_mse_{name}", []).append(float(aux["raw_mse"]))
        obj.sample_rt = logit_rt
        with torch.no_grad():
            g = torch.Generator(device="cpu").manual_seed(2000 + b)
            eps = torch.randn(x.shape, generator=g).to(device)
            t = torch.rand(x.shape[0], generator=g).to(device)
            z = (1 - t[:, None, None]) * x + t[:, None, None] * eps
            u = pol.head(z, t, t, cond)
            e = (u - (eps - x)).pow(2).mean(dim=(1, 2))
            for lo, hi in ((0, 0.3), (0.3, 0.7), (0.7, 1.01)):
                m = (t >= lo) & (t < hi)
                acc.setdefault(f"fm_err_t{lo}-{min(hi, 1)}", []).extend(e[m].tolist())
            one = torch.ones(x.shape[0], device=device)
            u1 = pol.head(eps, 0 * one, one, cond)
            acc.setdefault("onestep_err", []).extend((eps - u1 - x).pow(2).mean(dim=(1, 2)).tolist())
            acc.setdefault("zero_base", []).extend(x.pow(2).mean(dim=(1, 2)).tolist())
    for k, v in acc.items():
        out[k] = round(float(np.mean(v)), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=["OpenDrawer", "TurnOnMicrowave"])
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    for ck in a.ckpts:
        print("MFPROBE", json.dumps(probe(ck, a.tasks, a.batches, a.bs, a.device)), flush=True)


if __name__ == "__main__":
    main()
