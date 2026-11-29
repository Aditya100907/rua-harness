"""Progress / done monitor on a frozen policy's vision features (explore idea 1, Nov 29).

The policy should say when it is done, so run_skill can stop itself and hand back to the agent without the
simulator's success flag, and so the agent can check a step without an LLM call (litreview file 61, option T3).
Labels are free: progress = frame / (episode length - 1) on the training demos. Nothing at test time uses the
simulator: the monitor sees the same images and robot state as the policy.

  features: python -m policy.done_head features --ckpt CK --out feats.npz [--stride 3]   (GPU)
  fit:      python -m policy.done_head fit --feats feats.npz --out CK.progress.pt          (CPU is fine)
  use:      Monitor(path).progress(vis_tokens, state_norm, task)  (policy/eval.py --monitor)

Features: per-camera mean of the policy's vision tokens (2 x 512) + normalized 16-number state + task one-hot.
Demos the checkpoint's run did not train on (its episodes_json) are the validation set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pool(vis, n_cams: int):
    """[B, K*N, D] vision tokens -> [B, K*D] per-camera means."""
    B, KN, D = vis.shape
    return vis.float().reshape(B, n_cams, KN // n_cams, D).mean(2).reshape(B, n_cams * D)


def head(in_dim: int, hidden: int = 256):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(in_dim, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))


def features(args) -> None:
    import torch
    from policy.data import RoboCasaDataset, collate, load_norm_stats
    from policy.model import load_policy
    from dem import preprocess_images
    ck = Path(args.ckpt)
    cfg = json.loads((ck.parent / "config.json").read_text())
    stats = load_norm_stats(ck.parent / "norm_stats.json")
    ds = RoboCasaDataset(cfg["tasks"], cams=tuple(cfg["cams"]), norm_stats=stats, clip=cfg.get("clip_norm", 0.0))
    train_eps = json.loads(Path(cfg["episodes_json"]).read_text()) if cfg.get("episodes_json") else None
    idx = np.arange(0, len(ds), args.stride)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    policy = load_policy(str(ck)).to(dev).eval()
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=args.batch, num_workers=args.workers,
                                     collate_fn=collate, shuffle=False)
    F, S, T, P, E, FR = [], [], [], [], [], []
    k = len(cfg["cams"])
    for i, b in enumerate(dl):
        imgs = preprocess_images(b["images"].to(dev), size=256)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            vis = policy.encode_vision(imgs)
        F.append(pool(vis, k).cpu().numpy().astype(np.float16))
        S.append(b["state"].numpy()); T.append(b["task"].numpy()); P.append(b["progress"].numpy())
        if i % 50 == 0:
            print(f"batch {i} of {len(dl)}", flush=True)
    rows = ds.index[idx]
    E, FR = rows[:, 1], rows[:, 2]
    tasks = cfg["tasks"]
    held = np.array([train_eps is not None and int(e) not in set(train_eps.get(tasks[int(t)], []))
                     for t, e in zip(rows[:, 0], E)])
    np.savez_compressed(args.out, feats=np.concatenate(F), state=np.concatenate(S), task=np.concatenate(T),
                        progress=np.concatenate(P), episode=E, frame=FR, held=held, tasks=np.array(tasks),
                        ckpt=str(ck), n_cams=k)
    print(f"saved {len(idx)} frames ({held.sum()} held-out) to {args.out}")


def _inputs(d, n_tasks):
    oh = np.eye(n_tasks, dtype=np.float32)[d["task"]]
    return np.concatenate([d["feats"].astype(np.float32), d["state"].astype(np.float32), oh], 1)


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(args) -> None:
    import torch
    d = dict(np.load(args.feats, allow_pickle=True))
    tasks = [str(t) for t in d["tasks"]]
    x = _inputs(d, len(tasks))
    y = d["progress"].astype(np.float32)
    tr, va = ~d["held"], d["held"]
    if va.sum() == 0:            # no held-out demos recorded: hold out every 10th episode
        va = (d["episode"] % 10) == 0
        tr = ~va
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    xt = torch.as_tensor((x - mu) / sd)
    yt = torch.as_tensor(y)
    torch.manual_seed(0)
    net = head(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    ti = np.where(tr)[0]
    for step in range(args.steps):
        b = torch.as_tensor(np.random.default_rng(step).choice(ti, 512))
        loss = torch.nn.functional.mse_loss(torch.sigmoid(net(xt[b]).squeeze(-1)), yt[b])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(xt).squeeze(-1)).numpy()
    rep = {"n_train": int(tr.sum()), "n_val": int(va.sum())}
    for name, m in (("train", tr), ("val", va)):
        rep[f"{name}_mae"] = float(np.abs(p[m] - y[m]).mean())
        rep[f"{name}_auroc_last10_vs_first80"] = auroc(p[m & (y >= 0.9)], p[m & (y < 0.8)])
        for ti_, t in enumerate(tasks):
            mm = m & (d["task"] == ti_)
            rep[f"{name}_mae_{t}"] = float(np.abs(p[mm] - y[mm]).mean())
    print(json.dumps(rep, indent=1))
    torch.save({"state_dict": net.state_dict(), "mu": mu, "sd": sd, "tasks": tasks, "n_cams": int(d["n_cams"]),
                "ckpt": str(d["ckpt"]), "report": rep}, args.out)
    Path(str(args.out) + ".json").write_text(json.dumps(rep, indent=1))


class Monitor:
    """Loaded progress head. progress(vis, state_norm, task) -> float in [0, 1]."""

    def __init__(self, path: str):
        import torch
        self.torch = torch
        z = torch.load(path, map_location="cpu", weights_only=False)
        self.tasks, self.k, self.ckpt = z["tasks"], z["n_cams"], z["ckpt"]
        self.mu, self.sd = z["mu"], z["sd"]
        self.net = head(len(self.mu))
        self.net.load_state_dict(z["state_dict"])
        self.net.eval()

    def progress(self, vis, state_norm, task: str) -> float:
        f = pool(vis, self.k).cpu().numpy()[0]
        oh = np.eye(len(self.tasks), dtype=np.float32)[self.tasks.index(task)]
        x = (np.concatenate([f, np.asarray(state_norm, np.float32), oh]) - self.mu) / self.sd
        with self.torch.no_grad():
            return float(self.torch.sigmoid(self.net(self.torch.as_tensor(x[None], dtype=self.torch.float32))))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("features")
    a.add_argument("--ckpt", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--stride", type=int, default=3)
    a.add_argument("--batch", type=int, default=128)
    a.add_argument("--workers", type=int, default=6)
    b = sub.add_parser("fit")
    b.add_argument("--feats", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--steps", type=int, default=6000)
    args = ap.parse_args()
    {"features": features, "fit": fit}[args.cmd](args)


if __name__ == "__main__":
    main()
