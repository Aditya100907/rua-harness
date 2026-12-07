"""Pointing model: one camera image + a text -> the pixel of the grasp (or place) point. docs/pointing_model.md.

Frozen DINOv3 ConvNeXt-B (the encoder DEM uses; stages 2-4, strides 8/16/32) and frozen NeoBERT (DEM's
language encoder) feed a small trained head: the three stages are projected to 128 channels and summed
at stride 8, conditioned on the text (FiLM from the mean text token + camera id, then one cross-attention
layer from pixels to text tokens), decoded by two conv blocks and upsampled to a 64 x 64 heatmap
(4 px cells). A second output says whether the point is visible in this camera.

The text names the role: "grasp: <words>" or "place: <words>", where <words> is the structured command,
RoboCasa's instruction, or the object name (training draws one of the three at random).

    python -m policy.pointer train --data $SCR/pointer --out $PROJ/checkpoints/pointer_v1 --steps 8000
    python -m policy.pointer eval --ckpt $PROJ/checkpoints/pointer_v1/pointer.pt --data $SCR/pointer
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CAMS = ("left", "right", "wrist")
GRID = 64                     # heatmap cells per side; 256 / 64 = 4 px per cell
DINO = "facebook/dinov3-convnext-base-pretrain-lvd1689m"
NEOBERT = "chandar-lab/NeoBERT"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ------------------------------------------------------------------ model

class Head(nn.Module):
    def __init__(self, d: int = 128, text_dim: int = 768, dims=(256, 512, 1024)):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(c, d, 1) for c in dims])
        self.cam = nn.Embedding(len(CAMS), d)
        self.txt = nn.Linear(text_dim, d)
        self.film = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2 * d))
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.pos = nn.Parameter(torch.zeros(1, d, 32, 32))
        blk = lambda: nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.GroupNorm(8, d), nn.GELU())
        self.dec = nn.Sequential(blk(), blk())
        self.up = nn.Sequential(nn.Conv2d(d, d // 2, 3, padding=1), nn.GroupNorm(8, d // 2), nn.GELU(),
                                nn.Conv2d(d // 2, 1, 1))
        self.vis = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, feats, tok, mask, cam):
        x = sum(F.interpolate(p(f), size=(32, 32), mode="bilinear", align_corners=False) if f.shape[-1] != 32
                else p(f) for p, f in zip(self.proj, feats)) + self.pos
        t = self.txt(tok)                                                    # [B, L, d]
        m = mask.float()[..., None]
        pooled = (t * m).sum(1) / m.sum(1).clamp(min=1)
        g, b = self.film(pooled + self.cam(cam)).chunk(2, -1)
        x = x * (1 + g[..., None, None]) + b[..., None, None]
        B, d, H, W = x.shape
        q = x.flatten(2).transpose(1, 2)                                     # [B, HW, d]
        a, _ = self.attn(self.norm(q), t, t, key_padding_mask=~mask)
        x = (q + a).transpose(1, 2).reshape(B, d, H, W)
        x = self.dec(x)
        vis = self.vis(torch.cat([x.mean((2, 3)), x.amax((2, 3))], -1))[:, 0]
        x = F.interpolate(x, size=(GRID, GRID), mode="bilinear", align_corners=False)
        return self.up(x)[:, 0], vis                                         # [B, 64, 64], [B]


class Backbones(nn.Module):
    """Frozen DINOv3 ConvNeXt-B + NeoBERT, with a text cache."""

    def __init__(self, device):
        super().__init__()
        from transformers import AutoModel
        from dem.language import LanguageEncoder
        self.dino = AutoModel.from_pretrained(DINO).eval().to(device)
        self.lang = LanguageEncoder(NEOBERT, max_tokens=32).to(device)
        for p in self.parameters():
            p.requires_grad_(False)
        self.device = device
        self.cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def image_feats(self, imgs: torch.Tensor):
        """uint8-range [B, 3, 256, 256] float in [0, 1] -> stage 2, 3, 4 maps (strides 8, 16, 32)."""
        x = (imgs - MEAN.to(imgs.device)) / STD.to(imgs.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=imgs.is_cuda):
            h = self.dino(pixel_values=x, output_hidden_states=True).hidden_states
        return [h[2].float(), h[3].float(), h[4].float()]

    @torch.no_grad()
    def text(self, texts: list[str]):
        new = sorted({t for t in texts if t not in self.cache})
        for i in range(0, len(new), 256):
            chunk = new[i:i + 256]
            tok, m = self.lang(chunk)
            for k, s in enumerate(chunk):
                self.cache[s] = (tok[k].half(), m[k])
        tok = torch.stack([self.cache[t][0] for t in texts]).float()
        m = torch.stack([self.cache[t][1] for t in texts])
        return tok, m


def decode(logits: torch.Tensor) -> np.ndarray:
    """[B, 64, 64] -> [B, 3] (u, v, peak probability) in 256-px pixel-index coordinates: argmax cell,
    refined by a soft-argmax over its 5 x 5 neighbourhood."""
    B = logits.shape[0]
    p = logits.flatten(1).softmax(-1).reshape(B, GRID, GRID).float().cpu().numpy()
    out = np.zeros((B, 3))
    for b in range(B):
        r, c = np.unravel_index(p[b].argmax(), p[b].shape)
        r0, r1, c0, c1 = max(r - 2, 0), min(r + 3, GRID), max(c - 2, 0), min(c + 3, GRID)
        w = p[b, r0:r1, c0:c1]
        rr, cc = np.mgrid[r0:r1, c0:c1]
        rf, cf = (w * rr).sum() / w.sum(), (w * cc).sum() / w.sum()
        out[b] = ((cf + 0.5) * 256 / GRID - 0.5, (rf + 0.5) * 256 / GRID - 0.5, p[b].max())
    return out


def target_map(uv: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """(u, v) pixel -> normalized Gaussian over the 64 x 64 cells."""
    cu, cv = (uv[0] + 0.5) * GRID / 256 - 0.5, (uv[1] + 0.5) * GRID / 256 - 0.5
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    g = np.exp(-((xx - cu) ** 2 + (yy - cv) ** 2) / (2 * sigma ** 2))
    return (g / g.sum()).astype(np.float32)


# ------------------------------------------------------------------ texts

def role_text(role: str, words: str) -> str:
    return f"{role}: {words.strip()}"


def train_texts(s: dict, role: str) -> list[str]:
    if role == "grasp":
        return [role_text("grasp", s["kv_text"]), role_text("grasp", s["lang"]), role_text("grasp", s["object"])]
    return [role_text("place", s["kv_text"]), role_text("place", s["lang"]), role_text("place", s["target"])]


# ------------------------------------------------------------------ data

def load_rows(files: list[Path]) -> list[dict]:
    import pickle
    rows = []
    for p in files:
        with open(p, "rb") as f:
            rows += pickle.load(f)
    return rows


def items(rows: list[dict]) -> list[tuple[int, str, str]]:
    """(row, camera, role) for every in-image point (in bounds and not occluded)."""
    out = []
    for i, s in enumerate(rows):
        for role in ("grasp", "place"):
            if s.get(f"{role}_world") is None:
                continue
            if role == "place" and not (s.get("has_place") or s["task"].startswith(("PickPlace", "CoffeeSetupMug"))):
                continue
            for c in CAMS:
                if c in s.get("img", CAMS):     # LIBERO samples have no right camera; rows without images: all
                    out.append((i, c, role))
    return out


class PointSet(torch.utils.data.Dataset):
    def __init__(self, rows, its, train: bool):
        self.rows, self.its, self.train = rows, its, train

    def __len__(self):
        return len(self.its)

    def __getitem__(self, k):
        from PIL import Image
        i, c, role = self.its[k]
        s = self.rows[i]
        img = np.asarray(Image.open(io.BytesIO(s["img"][c])).convert("RGB"))
        vis = bool(s[f"{role}_vis"][c])
        px = s[f"{role}_px"][c]
        tm = target_map(np.array(px[:2])) if vis else np.zeros((GRID, GRID), np.float32)
        texts = train_texts(s, role)
        text = random.choice(texts) if self.train else texts[0]
        return {"img": torch.from_numpy(img.copy()).permute(2, 0, 1), "tm": torch.from_numpy(tm),
                "vis": torch.tensor(float(vis)), "cam": torch.tensor(CAMS.index(c)), "text": text, "k": k}


def collate(b):
    out = {k: torch.stack([x[k] for x in b]) for k in ("img", "tm", "vis", "cam")}
    out["text"] = [x["text"] for x in b]
    out["k"] = [x["k"] for x in b]
    return out


def jitter(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    br = 1 + 0.2 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)
    ct = 1 + 0.2 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * ct + m * br).clamp(0, 1)


# ------------------------------------------------------------------ inference wrapper

class Pointer:
    """Loaded model for test time. point(images, text) uses images only (no simulator state)."""

    def __init__(self, ckpt: str, device: str | None = None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.cfg = sd.get("config", {})
        self.head = Head(d=self.cfg.get("d", 128)).to(dev).eval()
        self.head.load_state_dict(sd["head"])
        self.bb = Backbones(dev)
        self.device = dev

    @torch.no_grad()
    def point(self, images: dict, text: str, role: str = "grasp") -> dict:
        """images: camera -> [256, 256, 3] uint8 (top row first). Returns camera -> {u, v, peak, vis}."""
        cams = [c for c in CAMS if c in images]
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(images[c])).permute(2, 0, 1) for c in cams])
        x = x.to(self.device).float() / 255
        feats = self.bb.image_feats(x)
        tok, m = self.bb.text([role_text(role, text)] * len(cams))
        logits, vis = self.head(feats, tok, m, torch.tensor([CAMS.index(c) for c in cams], device=self.device))
        dec = decode(logits)
        vp = torch.sigmoid(vis).float().cpu().numpy()
        return {c: {"u": float(dec[k, 0]), "v": float(dec[k, 1]), "peak": float(dec[k, 2]), "vis": float(vp[k])}
                for k, c in enumerate(cams)}


    @torch.no_grad()
    def heatmaps(self, images: dict, text: str, role: str = "grasp") -> dict:
        """As point, but the whole [GRID, GRID] probability map per camera: camera -> {prob, vis}."""
        cams = [c for c in CAMS if c in images]
        x = torch.stack([torch.from_numpy(np.ascontiguousarray(images[c])).permute(2, 0, 1) for c in cams])
        x = x.to(self.device).float() / 255
        feats = self.bb.image_feats(x)
        tok, m = self.bb.text([role_text(role, text)] * len(cams))
        logits, vis = self.head(feats, tok, m, torch.tensor([CAMS.index(c) for c in cams], device=self.device))
        B = logits.shape[0]
        p = logits.flatten(1).softmax(-1).reshape(B, GRID, GRID).float().cpu().numpy()
        vp = torch.sigmoid(vis).float().cpu().numpy()
        return {c: {"prob": p[k], "vis": float(vp[k])} for k, c in enumerate(cams)}


def choose_camera(pred: dict, cams=("left", "right", "wrist")) -> str:
    """The camera whose prediction is most trusted: visibility probability times heatmap peak."""
    return max([c for c in cams if c in pred], key=lambda c: pred[c]["vis"] * pred[c]["peak"])


def lift(uv, depth: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray | None:
    from simlib.camera import pixel_to_world
    u, v = int(round(min(max(uv[0], 0), 255))), int(round(min(max(uv[1], 0), 255)))
    if not depth[v, u] > 0:
        return None
    return np.asarray(pixel_to_world([u, v], depth.astype(np.float64), K.astype(np.float64), T), np.float64)


def lift_pm(uv, pm) -> np.ndarray | None:
    """LIBERO: a 256-px pixel -> the xyz of the [3, S, S] point map (robot base frame) at that pixel, as
    policy/libero/full_system.pointer_point lifts it."""
    S = pm.shape[-1]
    k = S / 256
    x = np.asarray(pm[:, min(int(max(uv[1], 0) * k), S - 1), min(int(max(uv[0], 0) * k), S - 1)], np.float64)
    return x if np.isfinite(x).all() else None


# ------------------------------------------------------------------ evaluation

def evaluate(pointer: Pointer, rows: list[dict], role: str = "grasp", prior: dict | None = None,
             text_key: str = "kv_text") -> list[dict]:
    """Per sample and strategy: pixel error (cameras where the point is visible) and 3D error after lifting
    the predicted pixel with that camera's depth. prior: task -> camera -> median training pixel."""
    from PIL import Image
    out = []
    for s in rows:
        if s.get(f"{role}_world") is None:
            continue
        cams_s = [c for c in CAMS if c in s["img"]]
        imgs = {c: np.asarray(Image.open(io.BytesIO(s["img"][c])).convert("RGB")) for c in cams_s}
        if text_key == "words":             # what full_system gives at test time: the object or the place words
            words = s["object"] if role == "grasp" else s["target"]
        else:
            words = s[text_key] if text_key in ("kv_text", "lang") else s["object"]
        pred = pointer.point(imgs, words, role)
        true = np.asarray(s[f"{role}_world"])
        r = {"task": s["task"], "episode": s["episode"], "set": s.get("set", ""), "object": s["object"],
             "text": words, "role": role}
        for c in cams_s:
            p, gt = pred[c], s[f"{role}_px"][c]
            r[f"vis_true_{c}"] = int(s[f"{role}_vis"][c])
            r[f"vis_prob_{c}"] = round(p["vis"], 3)
            r[f"peak_{c}"] = round(p["peak"], 3)
            r[f"px_err_{c}"] = round(float(np.hypot(p["u"] - gt[0], p["v"] - gt[1])), 1) if s[f"{role}_vis"][c] else ""
            q = lift_pm((p["u"], p["v"]), s["pm"][c]) if "pm" in s else \
                lift((p["u"], p["v"]), np.asarray(s["depth"][c], np.float32), s["K"][c], s["T"][c])
            r[f"err3d_{c}"] = round(100 * float(np.linalg.norm(q - true)), 1) if q is not None else ""
            if prior is not None and "pm" not in s and s["task"] in prior and c in prior[s["task"]]:
                pu, pv = prior[s["task"]][c]
                q = lift((pu, pv), np.asarray(s["depth"][c], np.float32), s["K"][c], s["T"][c])
                r[f"prior3d_{c}"] = round(100 * float(np.linalg.norm(q - true)), 1) if q is not None else ""
                r[f"prior_px_{c}"] = round(float(np.hypot(pu - gt[0], pv - gt[1])), 1) if s[f"{role}_vis"][c] else ""
        for name, cams in (("best", CAMS), ("best_lr", ("left", "right"))):
            if not any(c in pred for c in cams):
                continue
            c = choose_camera(pred, cams)
            r[f"cam_{name}"] = c
            r[f"err3d_{name}"] = r[f"err3d_{c}"]
        out.append(r)
    return out


def summarize(res: list[dict]) -> dict:
    def stat(vals):
        v = np.array([x for x in vals if x != ""], float)
        if not len(v):
            return {}
        return {"n": int(len(v)), "median": round(float(np.median(v)), 1), "p75": round(float(np.percentile(v, 75)), 1),
                "lt5": round(float((v < 5).mean()), 3), "lt10": round(float((v < 10).mean()), 3)}
    out = {}
    for t in sorted({r["task"] for r in res}) + ["ALL"]:
        rs = [r for r in res if t in ("ALL", r["task"])]
        out[t] = {k: stat([r.get(k, "") for r in rs]) for k in
                  ["px_err_left", "px_err_right", "px_err_wrist", "err3d_left", "err3d_right", "err3d_wrist",
                   "err3d_best", "err3d_best_lr", "prior3d_left", "prior3d_wrist", "prior_px_left"]}
    return out


def task_prior(rows: list[dict], role: str = "grasp") -> dict:
    pri = {}
    for t in sorted({s["task"] for s in rows}):
        pri[t] = {}
        for c in CAMS:
            pts = [s[f"{role}_px"][c][:2] for s in rows if s["task"] == t and s.get(f"{role}_vis", {}).get(c)
                   and s["frame"] == 0]
            if pts:
                pri[t][c] = tuple(float(x) for x in np.median(np.array(pts), 0))
    return pri


# ------------------------------------------------------------------ training

def train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((data / "train").glob("*.pkl"))
    rows = load_rows(files)
    its = items(rows)
    print(f"{len(rows)} training samples from {len(files)} files, {len(its)} (sample, camera, role) items; "
          f"{sum(rows[i][f'{r}_vis'][c] for i, c, r in its)} visible", flush=True)
    evs = {n: load_rows(sorted((data / n).glob("*.pkl"))) for n in ("heldout_seen", "val_unseen")}
    bb = Backbones(dev)
    head = Head(d=a.d).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    dl = torch.utils.data.DataLoader(PointSet(rows, its, True), batch_size=a.batch, shuffle=True,
                                     num_workers=a.workers, collate_fn=collate, drop_last=True,
                                     persistent_workers=a.workers > 0)
    # text cache: every training string once
    bb.text(sorted({t for s in rows for r in ("grasp", "place") for t in train_texts(s, r)}))
    print(f"text cache: {len(bb.cache)} strings", flush=True)
    step, t0, log = 0, time.time(), []
    prior = task_prior(rows)
    (out / "prior.json").write_text(json.dumps(prior, indent=1))
    while step < a.steps:
        for b in dl:
            x = jitter(b["img"].to(dev).float() / 255)
            feats = bb.image_feats(x)
            tok, m = bb.text(b["text"])
            logits, vis = head(feats, tok, m, b["cam"].to(dev))
            tm, v = b["tm"].to(dev), b["vis"].to(dev)
            ce = -(tm.flatten(1) * logits.flatten(1).log_softmax(-1)).sum(-1)
            loss_hm = (ce * v).sum() / v.sum().clamp(min=1)
            loss_vis = F.binary_cross_entropy_with_logits(vis, v)
            loss = loss_hm + a.vis_weight * loss_vis
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} loss_hm {loss_hm.item():.3f} loss_vis {loss_vis.item():.3f} "
                      f"{(time.time() - t0) / step:.3f} s/step", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                ck = {"head": head.state_dict(), "config": {"d": a.d, "step": step, "data": str(data),
                                                             "dino": DINO, "neobert": NEOBERT}}
                torch.save(ck, out / "pointer.pt")
                p = Pointer.__new__(Pointer)
                p.head, p.bb, p.device, p.cfg = head.eval(), bb, dev, ck["config"]
                summ = {}
                for n, r in evs.items():
                    if not r:
                        continue
                    if "pm" in r[0]:
                        summ[n] = summarize(evaluate(p, r, "grasp", text_key="words"))
                        summ[n + "_place"] = summarize(evaluate(p, r, "place", text_key="words"))
                    else:
                        summ[n] = summarize(evaluate(p, r, prior=prior))
                head.train()
                log.append({"step": step, **{n: s.get("ALL", {}) for n, s in summ.items()}})
                print(json.dumps({"step": step, "eval": {n: {k: v for k, v in s["ALL"].items()
                                                              if k in ("err3d_best", "err3d_left", "px_err_left")}
                                                          for n, s in summ.items()}}), flush=True)
                (out / "train_log.json").write_text(json.dumps(log, indent=1))
            if step >= a.steps:
                break
    print("TRAIN DONE", flush=True)


def cmd_eval(a):
    import csv
    p = Pointer(a.ckpt)
    data = Path(a.data)
    prior = json.loads((Path(a.ckpt).parent / "prior.json").read_text())
    allres = {}
    for n in ("heldout_seen", "val_unseen"):
        rows = load_rows(sorted((data / n).glob("*.pkl")))
        for tk in a.text_keys:
            res = evaluate(p, rows, prior=prior, text_key=tk)
            for r in res:
                r["text_key"] = tk
            allres[f"{n}/{tk}"] = res
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for rs in allres.values() for r in rs for k in r})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for rs in allres.values():
            w.writerows(rs)
    summ = {n: summarize(rs) for n, rs in allres.items()}
    out.with_suffix(".json").write_text(json.dumps(summ, indent=1))
    for n, s in summ.items():
        for t, d in s.items():
            print(n, t, {k: (v.get("median"), v.get("lt10"), v.get("n")) for k, v in d.items() if v})


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=8000)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--d", type=int, default=128)
    t.add_argument("--vis-weight", type=float, default=0.5)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--seed", type=int, default=0)
    e = sp.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--text-keys", nargs="+", default=["kv_text", "object"])
    a = ap.parse_args()
    train(a) if a.cmd == "train" else cmd_eval(a)


if __name__ == "__main__":
    main()
