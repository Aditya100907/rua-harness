"""T4b/c (orders Dec 18; design research file 390, bars file 395): done / stuck head on the policy's own features.

Data: T4a reruns (policy.eval --save-frames 4 --post-success 24), one npz per episode with, at every policy query,
the pooled vision features (feat), normalized state (feat_sn) and query step (feat_t), and every 4 steps the task's
success predicate (succ at steps t). Nothing the head sees comes from the simulator; succ only makes labels.

Labels per query at step t (file 390):
  done     g holds at t and at every snapshot in (t, t + 12]  (stable done; the snapshots are 4 steps apart)
  stuck    g never holds at or after t (the episode fails from here on: P(no success in the remaining budget))
  running  otherwise
Inputs: feat, feat_sn, state change over the last 4 queries (feat_sn[t] - feat_sn[t-4]), elapsed share t / horizon.

Split (no episode in two parts): HOLDOUT_TASKS never trained on (test 3, generalization); the other tasks by seed:
1000-1029 train, 1030-1039 tune (thresholds), 1040-1049 test.

Use rule (file 390): say done when p_done > th_d on 2 consecutive queries; hand back when p_stuck > th_s.
Episode-level metrics on test episodes:
  false_done   share of failed episodes where done is called (bar: <= 5%)
  done_recall  share of successful episodes where done is called within 24 steps after the first success
  time_saved   successful episodes: 1 - (step of the done call, else horizon) / horizon (vs the time cap)
  stuck_auc    AUROC of p_stuck at the first query after 25% of the horizon, failed vs successful episodes
Baselines on the same episodes: time cap (always run to the horizon) and stopped-moving (done when the state
change over the last k queries is under a threshold; k and threshold tuned on the tune seeds).

    python -m policy.t4_head build --root $PROJ/t4a_v3 --run fsc_points_3d_dist_all18_150000 ... --out data.npz
    python -m policy.t4_head fit --data data.npz --out head.pt --report report.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

HOLDOUT_TASKS = ("OpenStandMixerHead", "PickPlaceToasterToCounter", "TurnOffStove", "CloseFridge")
TRAIN, TUNE, TEST = range(1000, 1030), range(1030, 1040), range(1040, 1050)
STABLE, HIST, LATE = 12, 4, 24


def episode_rows(d: dict) -> dict | None:
    """One episode's per-query inputs and labels."""
    if "feat" not in d or len(d["feat_t"]) == 0:
        return None
    ft = np.asarray(d["feat_t"])
    st, g = np.asarray(d["t"]), np.asarray(d["succ"]).astype(bool)
    H = int(d["horizon"])
    sn = np.asarray(d["feat_sn"], np.float32)
    done, stuck, unk = np.zeros(len(ft), bool), np.zeros(len(ft), bool), np.zeros(len(ft), bool)
    for k, t in enumerate(ft):
        now = g[st <= t][-1] if (st <= t).any() else False
        win = g[(st > t) & (st <= t + STABLE)]
        seen = (st >= t + STABLE).any()
        done[k] = bool(now) and win.all() and seen
        unk[k] = bool(now) and win.all() and not seen      # holds, but too little time after it to call it stable
        stuck[k] = not g[st >= t].any()
    dsn = sn - sn[np.maximum(np.arange(len(sn)) - HIST, 0)]
    x = np.concatenate([np.asarray(d["feat"], np.float32), sn, dsn, (ft / H)[:, None].astype(np.float32)], 1)
    lab = np.where(done, 1, np.where(stuck, 2, np.where(unk, -1, 0)))   # 0 running, 1 done, 2 stuck, -1 unlabelled
    first = int(np.argmax(g)) if g.any() else -1
    return {"x": x, "y": lab, "t": ft, "H": H, "success": int(d["success"]), "steps": int(d["steps"]),
            "t_succ": int(st[first]) if first >= 0 else -1, "move": np.abs(dsn[:, [0, 1, 2, 7, 8, 9]]).sum(1)}


def build(a) -> None:
    X, Y, T, EP, meta = [], [], [], [], []
    for run in a.run:
        for f in sorted(glob.glob(str(Path(a.root) / run / "frames" / "*.npz"))):
            d = dict(np.load(f, allow_pickle=False))
            r = episode_rows(d)
            if r is None:
                continue
            task, seed = Path(f).stem.rsplit("_s", 1)
            e = len(meta)
            meta.append({"run": run, "task": task, "seed": int(seed), "H": r["H"], "success": r["success"],
                         "steps": r["steps"], "t_succ": r["t_succ"]})
            X.append(r["x"]); Y.append(r["y"]); T.append(r["t"]); EP.append(np.full(len(r["y"]), e))
            meta[-1]["move"] = r["move"].round(5).tolist()
    np.savez_compressed(a.out, x=np.concatenate(X).astype(np.float16), y=np.concatenate(Y), t=np.concatenate(T),
                        ep=np.concatenate(EP), meta=json.dumps(meta))
    yy = np.concatenate(Y)
    n = np.bincount(yy[yy >= 0], minlength=3)
    print(f"{len(meta)} episodes, {len(yy)} queries: running {n[0]} done {n[1]} stuck {n[2]} unlabelled {(yy < 0).sum()}")


def part(m: dict) -> str:
    if m["task"] in HOLDOUT_TASKS:
        return "holdout_task"
    s = m["seed"]
    return "train" if s in TRAIN else "tune" if s in TUNE else "test" if s in TEST else "other"


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def episode_calls(p_done: np.ndarray, t: np.ndarray, th: float) -> int | None:
    """Step of the done call: p_done > th on 2 consecutive queries (None if never)."""
    hit = p_done > th
    for k in range(1, len(hit)):
        if hit[k] and hit[k - 1]:
            return int(t[k])
    return None


def episode_metrics(eps: list[int], meta: list, score: dict, th: float) -> dict:
    """score[e] = (t, p_done) per episode; returns the episode-level metrics."""
    fd = rec = 0
    nf = ns = 0
    saved = []
    for e in eps:
        m = meta[e]
        t, p = score[e]
        c = episode_calls(p, t, th)
        if m["success"]:
            ns += 1
            ok = c is not None and m["t_succ"] >= 0 and m["t_succ"] - 8 <= c <= m["t_succ"] + LATE
            rec += ok
            saved.append(1 - (c if ok else m["H"]) / m["H"])
        else:
            nf += 1
            fd += c is not None
    return {"false_done": round(fd / max(1, nf), 4), "n_fail": nf, "done_recall": round(rec / max(1, ns), 4),
            "n_success": ns, "time_saved": round(float(np.mean(saved)) if saved else 0.0, 4)}


def tune_threshold(eps, meta, score, max_fd: float = 0.05) -> float:
    """Highest recall on the tune episodes with false done <= max_fd (ties: higher threshold)."""
    best, best_th = -1.0, 0.99
    for th in np.linspace(0.3, 0.99, 70):
        r = episode_metrics(eps, meta, score, th)
        if r["false_done"] <= max_fd and r["done_recall"] > best:
            best, best_th = r["done_recall"], float(th)
    return best_th


def make_net(torch, d_in: int):
    return torch.nn.Sequential(torch.nn.Linear(d_in, 256), torch.nn.GELU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 1))


def train_one(torch, x, yb, xv, yv, steps: int, name: str = ""):
    """One binary head, early-stopped on the tune episodes' loss (no test data used)."""
    torch.manual_seed(0)
    net = make_net(torch, x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    X, Y, XV, YV = (torch.as_tensor(v) for v in (x, yb, xv, yv))
    pw = ((1 - Y.mean()) / Y.mean().clamp(min=1e-3)).clamp(max=20.0)        # rare positives (done)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    best, best_sd, best_it = float("inf"), None, 0
    for it in range(steps):
        net.train()
        i = torch.randint(0, len(X), (min(512, len(X)),))
        loss = bce(net(X[i])[:, 0], Y[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 50 == 0 and len(XV):
            net.eval()
            with torch.no_grad():
                vl = float(bce(net(XV)[:, 0], YV))
            if vl < best:
                best, best_it, best_sd = vl, it, {k: v.clone() for k, v in net.state_dict().items()}
    if best_sd is not None:
        net.load_state_dict(best_sd)
    print(f"{name}: kept step {best_it} (tune loss {best:.4f})", flush=True)
    return net.eval()


def fit(a) -> None:
    import torch
    d = np.load(a.data, allow_pickle=False)
    x, y, t, ep = d["x"].astype(np.float32), d["y"], d["t"], d["ep"]
    meta = json.loads(str(d["meta"]))
    parts = np.array([part(m) for m in meta])
    tr = (parts[ep] == "train") & (y >= 0)
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    xn = (x - mu) / sd
    tu = (parts[ep] == "tune") & (y >= 0)
    nets = {k: train_one(torch, xn[tr], (y[tr] == lab).astype(np.float32), xn[tu], (y[tu] == lab).astype(np.float32),
                         a.steps, name=k) for k, lab in (("done", 1), ("stuck", 2))}
    with torch.no_grad():
        pd_ = torch.sigmoid(nets["done"](torch.as_tensor(xn))[:, 0]).numpy()
        ps_ = torch.sigmoid(nets["stuck"](torch.as_tensor(xn))[:, 0]).numpy()
    score_h = {e: (t[ep == e], pd_[ep == e]) for e in range(len(meta))}
    stuck_p = {e: ps_[ep == e] for e in range(len(meta))}
    # stopped-moving baseline: "done" score = 1 when the state change over the last 4 queries is under a threshold
    best_bl, best_bl_r = None, -1
    tune_eps = [e for e in range(len(meta)) if parts[e] == "tune"]
    for thr in (0.002, 0.005, 0.01, 0.02, 0.04):
        sc = {e: (t[ep == e], (np.asarray(meta[e]["move"]) < thr).astype(float)) for e in range(len(meta))}
        r = episode_metrics(tune_eps, meta, sc, 0.5)
        if r["done_recall"] - r["false_done"] > best_bl_r:
            best_bl, best_bl_r = thr, r["done_recall"] - r["false_done"]
    score_bl = {e: (t[ep == e], (np.asarray(meta[e]["move"]) < best_bl).astype(float)) for e in range(len(meta))}
    th = tune_threshold(tune_eps, meta, score_h)
    rep = {"threshold_done": th, "stopped_moving_threshold": best_bl, "holdout_tasks": HOLDOUT_TASKS,
           "label_counts": {p: np.bincount(y[(parts[ep] == p) & (y >= 0)], minlength=3).tolist()
                            for p in ("train", "tune", "test", "holdout_task")}}
    for p in ("test", "holdout_task"):
        eps = [e for e in range(len(meta)) if parts[e] == p]
        rep[p] = {"head": episode_metrics(eps, meta, score_h, th), "stopped_moving": episode_metrics(eps, meta, score_bl, 0.5),
                  "time_cap": {"false_done": 0.0, "time_saved": 0.0}}
        early = []
        for e in eps:
            k = np.searchsorted(t[ep == e], 0.25 * meta[e]["H"])
            sp = stuck_p[e]
            if len(sp):
                early.append((sp[min(k, len(sp) - 1)], meta[e]["success"]))
        rep[p]["stuck_auc"] = round(auroc([s for s, ok in early if not ok], [s for s, ok in early if ok]), 4)
    print(json.dumps(rep, indent=1))
    torch.save({k: v.state_dict() for k, v in nets.items()} | {"mu": mu, "sd": sd, "th": th}, a.out)
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))


# --- fix round 1 (Dec 19): the first fit overfit (recall 37-73% on train seeds, 2-20% on tune seeds) ---
VARIANTS = {"mlp": dict(hidden=256, drop=0.1, wd=1e-2, n=1, lr=1e-3), "linear": dict(hidden=0, drop=0.0, wd=1e-1, n=1, lr=3e-3),
            "ens5": dict(hidden=64, drop=0.5, wd=1e-1, n=5, lr=3e-4)}


def add_first_delta(x: np.ndarray, ep: np.ndarray, n: int) -> np.ndarray:
    """Append each query's first n inputs (vision features, state) minus those of its episode's first query."""
    first = np.r_[True, ep[1:] != ep[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(ep)), 0))
    return np.concatenate([x, x[:, :n] - x[start][:, :n]], 1)


def pair_score(p: np.ndarray) -> float:
    """Highest threshold at which the 2-in-a-row rule still calls this episode."""
    return float(np.minimum(p[1:], p[:-1]).max()) if len(p) > 1 else 0.0


def exact_threshold(eps, meta, score, max_fd: float = 0.05) -> float:
    """Lowest threshold with false done <= max_fd on the failed episodes of eps (called when a pair is above it)."""
    f = sorted((pair_score(score[e][1]) for e in eps if not meta[e]["success"]), reverse=True)
    return f[int(max_fd * len(f))] if f else 0.99


def train_variant(torch, v: dict, x, y, xv, yv, steps: int) -> np.ndarray:
    """Mean validation-stopped logit model(s); returns a function x -> probability."""
    nets = []
    X, Y, XV, YV = (torch.as_tensor(q) for q in (x, y, xv, yv))
    pw = ((1 - Y.mean()) / Y.mean().clamp(min=1e-3)).clamp(max=20.0)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    for k in range(v["n"]):
        torch.manual_seed(k)
        L, h = torch.nn, v["hidden"]
        net = L.Sequential(L.Dropout(v["drop"]), L.Linear(x.shape[1], h), L.GELU(), L.Dropout(v["drop"]), L.Linear(h, 1)) \
            if h else L.Linear(x.shape[1], 1)
        opt = torch.optim.AdamW(net.parameters(), lr=v["lr"], weight_decay=v["wd"])
        best, sd = float("inf"), None
        for it in range(steps):
            net.train()
            i = torch.randint(0, len(X), (min(512, len(X)),))
            loss = bce(net(X[i])[:, 0], Y[i])
            opt.zero_grad(); loss.backward(); opt.step()
            if it % 50 == 0:
                net.eval()
                with torch.no_grad():
                    vl = float(bce(net(XV)[:, 0], YV))
                if vl < best:
                    best, sd = vl, {q: w.clone() for q, w in net.state_dict().items()}
        net.load_state_dict(sd)
        nets.append(net.eval())

    def prob(z):
        with torch.no_grad():
            return torch.stack([torch.sigmoid(n(torch.as_tensor(z))[:, 0]) for n in nets]).mean(0).numpy()
    return prob


def _load(path: str):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    return d["x"].astype(np.float32), d["y"], d["t"], d["ep"], meta, np.array([part(m) for m in meta])


def fit2(a) -> None:
    """Fit every variant; report TUNE seeds only, so a variant is chosen before anyone sees the test episodes."""
    import torch
    x, y, t, ep, meta, parts = _load(a.data)
    x = add_first_delta(x, ep, x.shape[1] - 17)                 # 17 = state change over 4 queries (16) + elapsed share
    tr, tu = (parts[ep] == "train") & (y >= 0), (parts[ep] == "tune") & (y >= 0)
    x = (x - x[tr].mean(0)) / (x[tr].std(0) + 1e-6)
    x = np.clip(x, -8, 8)
    out = {}
    tune = [e for e in range(len(meta)) if parts[e] == "tune"]
    for name, v in VARIANTS.items():
        for k, lab in (("done", 1), ("stuck", 2)):
            f = train_variant(torch, v, x[tr], (y[tr] == lab).astype(np.float32), x[tu], (y[tu] == lab).astype(np.float32), a.steps)
            out[f"{name}_{k}"] = f(x).astype(np.float32)
        sc = {e: (t[ep == e], out[f"{name}_done"][ep == e]) for e in range(len(meta))}
        th = exact_threshold(tune, meta, sc)
        out[f"{name}_th"] = np.float32(th)
        print("TUNE", name, json.dumps({"th": round(th, 4), **episode_metrics(tune, meta, sc, th)}), flush=True)
    np.savez_compressed(a.out, **out)


def score2(a) -> None:
    """The chosen variant on the held-out seeds and the never-trained tasks."""
    _, _, t, ep, meta, parts = _load(a.data)
    p = np.load(a.pred)
    sc = {e: (t[ep == e], p[f"{a.variant}_done"][ep == e]) for e in range(len(meta))}
    for q in ("test", "holdout_task"):
        eps = [e for e in range(len(meta)) if parts[e] == q]
        early = {0: [], 1: []}
        for e in eps:
            s = p[f"{a.variant}_stuck"][ep == e]
            early[int(meta[e]["success"])].append(s[min(np.searchsorted(t[ep == e], 0.25 * meta[e]["H"]), len(s) - 1)])
        print("SCORE", q, a.variant, json.dumps({**episode_metrics(eps, meta, sc, float(p[f"{a.variant}_th"])),
                                                 "stuck_auc": round(auroc(early[0], early[1]), 4)}), flush=True)


# --- fix round 2 (Dec 19): demo end frames as extra "done" examples, threshold from out-of-fold scores ---
DEMO_DONE, N_FOLDS = 15, 5       # success holds over a demo's last 15 steps (24 of 24 demos replayed, Dec 19)


def demo_frames(n: int, n_run: int = 4) -> tuple[list[int], list[int]]:
    """Frames of an n-step demo: [0, running frames..., done frames...] and their labels (frame 0 = running)."""
    done = [k for k in (n - 14, n - 10, n - 6, n - 2) if k > 0]
    last = n - DEMO_DONE - 9                       # leave a gap before success: those frames look done but are not
    run = sorted({int(k) for k in np.linspace(8, last, n_run)}) if last >= 8 else []
    return [0] + run + done, [0] * (1 + len(run)) + [1] * len(done)


def demo_rows(feat, sn, frames, hist_sn, H: int) -> np.ndarray:
    """Same inputs as a rollout query after add_first_delta (feat, sn, state change over 32 steps, t/H, deltas)."""
    base = np.concatenate([feat, sn], 1)
    return np.concatenate([base, sn - hist_sn, (np.asarray(frames) / H)[:, None], base - base[:1]], 1).astype(np.float32)


def cmd_demo(a) -> None:
    import os
    import torch
    from policy import paths
    from policy.data import RoboCasaDataset, load_norm_stats
    from policy.done_head import pool
    from policy.model import load_policy, wrap_dataset
    from policy.variants import prep_images
    ck = Path(a.ckpt)
    cfg = json.loads((ck.parent / "config.json").read_text())
    if cfg.get("depth_dir"):
        os.environ["RUA_DEPTH"] = cfg["depth_dir"]
    st = load_norm_stats(ck.parent / "norm_stats.json")
    tasks = [t for t in cfg["tasks"] if t not in HOLDOUT_TASKS][a.shard::a.nshards]
    tr = json.loads(Path(cfg["episodes_json"]).read_text()) if cfg.get("episodes_json") else {}
    from policy.extract_frames import episode_lengths
    eps = {}
    for t in tasks:
        al = sorted(tr.get(t) or range(len(episode_lengths(paths.task_dir(t)))))
        eps[t] = [al[int(i)] for i in np.linspace(0, len(al) - 1, min(a.demos, len(al)))]
    base = RoboCasaDataset(tasks, cams=tuple(cfg["cams"]), norm_stats=st, episodes=eps, quantiles=cfg.get("quantiles", "dataset"))
    ds = wrap_dataset(base, argparse.Namespace(**cfg))
    if hasattr(ds, "noise_m"):
        ds.noise_m = 0.0
    at = {(int(r[0]), int(r[1]), int(r[2])): i for i, r in enumerate(base.index)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pol = load_policy(str(ck)).to(dev).eval()
    X, Y, K = [], [], []
    for ti, t in enumerate(tasks):
        H, tb = paths.horizon(t), base.tables[ti]
        for ep in eps[t]:
            n = int(tb["lens"][ep])
            fr, lab = demo_frames(n)
            it = [ds[at[(ti, ep, k)]] for k in fr]
            with torch.no_grad():
                im = torch.cat([prep_images(q["images"], size=256, device=dev)[None] for q in it])
                f = pool(pol.encode_vision(im), len(cfg["cams"])).float().cpu().numpy()
            sn = np.stack([q["state"] for q in it])
            hist = np.stack([ds[at[(ti, ep, max(k - 8 * HIST, 0))]]["state"] for k in fr])
            X.append(demo_rows(f, sn, fr, hist, H)); Y += lab; K += [ti] * len(fr)
        print("DEMO", t, len(Y), flush=True)
    np.savez_compressed(a.out, x=np.concatenate(X).astype(np.float16), y=np.array(Y), task=np.array(tasks)[K])


def train_mix(torch, x, y, xd, yd, steps: int, seeds: int = 5, share: tuple = (96, 256)):
    """Dropout ensemble on balanced batches: 96 rollout done, 96 demo done, 256 rollout other, 64 demo running.
    Returns x -> mean logit. Without demos (xd None) their share goes to the rollouts."""
    g = {k: torch.as_tensor(v) for k, v in (("rp", x[y == 1]), ("rn", x[y != 1]))}
    n = {"rp": share[0], "rn": share[1]}
    if xd is not None:
        g |= {"dp": torch.as_tensor(xd[yd == 1]), "dn": torch.as_tensor(xd[yd != 1])}
        n |= {"dp": 96, "dn": 64}
    nets = []
    for k in range(seeds):
        torch.manual_seed(k)
        L = torch.nn
        net = L.Sequential(L.Dropout(0.5), L.Linear(x.shape[1], 64), L.GELU(), L.Dropout(0.5), L.Linear(64, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.1)
        Y = torch.cat([torch.full((m,), float(q in ("rp", "dp"))) for q, m in n.items()])
        for _ in range(steps):
            X = torch.cat([g[q][torch.randint(0, len(g[q]), (m,))] for q, m in n.items()])
            loss = L.functional.binary_cross_entropy_with_logits(net(X)[:, 0], Y)
            opt.zero_grad(); loss.backward(); opt.step()
        nets.append(net.eval())

    def logit(z):
        with torch.no_grad():
            return torch.stack([m(torch.as_tensor(z))[:, 0] for m in nets]).mean(0).numpy()
    return logit


def fit3(a) -> None:
    """Cross-fit over seeds 1000-1039; threshold on out-of-fold scores; print those only. --score opens the test parts."""
    import torch
    x, y, t, ep, meta, parts = _load(a.data)
    x = add_first_delta(x, ep, x.shape[1] - 17)
    seed = np.array([m["seed"] for m in meta])
    dev = np.isin(parts, ["train", "tune"])
    fit_q = dev[ep] & (y >= 0)
    mu, sd = x[fit_q].mean(0), x[fit_q].std(0) + 1e-6
    z = lambda v: np.clip((v - mu) / sd, -8, 8).astype(np.float32)   # noqa: E731
    x = z(x)
    xd = yd = None
    if a.demo:
        q = [np.load(f) for f in a.demo]
        assert not set(np.concatenate([v["task"] for v in q])) & set(HOLDOUT_TASKS)
        xd, yd = z(np.concatenate([v["x"] for v in q]).astype(np.float32)), np.concatenate([v["y"] for v in q])
        print("demo frames", len(yd), "done", int(yd.sum()), flush=True)
    oof, rest = np.full(len(y), -99.0, np.float32), np.zeros(len(y), np.float32)
    for f in range(N_FOLDS):
        hold = dev & (seed % N_FOLDS == f)
        fn = train_mix(torch, x[fit_q & ~hold[ep]], y[fit_q & ~hold[ep]], xd, yd, a.steps)
        p = fn(x)
        oof[hold[ep]] = p[hold[ep]]
        rest += p / N_FOLDS
    s = np.where(dev[ep], oof, rest)
    sc = {e: (t[ep == e], s[ep == e]) for e in range(len(meta))}
    de = [e for e in range(len(meta)) if dev[e]]
    f = sorted((float(np.minimum(sc[e][1][1:], sc[e][1][:-1]).max()) if len(sc[e][1]) > 1 else -99.0
                for e in de if not meta[e]["success"]), reverse=True)
    th = f[int(0.05 * len(f))]
    name = "demos" if a.demo else "no_demos"
    print("OOF", name, json.dumps({"th": round(th, 3), **episode_metrics(de, meta, sc, th)}), flush=True)
    if a.score:
        for q in ("test", "holdout_task"):
            print("SCORE", q, name, json.dumps(episode_metrics([e for e in range(len(meta)) if parts[e] == q], meta, sc, th)), flush=True)


# --- last round (Dec 19): a stuck signal read against a per-task time cap ---
def task_caps(meta: list, mult: float = 1.2, min_n: int = 5) -> np.ndarray:
    """Cap per episode: mult x p90 of the success steps of its task on seeds 1000-1039 (the horizon if under min_n)."""
    ok: dict = {}
    for m in meta:
        if m["success"] and m["t_succ"] >= 0 and 1000 <= m["seed"] < 1040:
            ok.setdefault(m["task"], []).append(m["t_succ"])
    return np.array([min(m["H"], mult * np.percentile(ok[m["task"]], 90)) if len(ok.get(m["task"], [])) >= min_n else m["H"]
                     for m in meta], float)


def stop_step(p, t, th: float, start: float) -> float:
    """First step, from start on, at which p > th on 2 consecutive queries (inf if never)."""
    h = (p[1:] > th) & (p[:-1] > th) & (t[1:] >= start)
    return float(t[1:][h][0]) if h.any() else float("inf")


def stop_metrics(eps, meta, caps, score, th: float) -> dict:
    """Robot time / horizon and successes kept (success reached by the stop), cap alone and cap + stuck signal."""
    tc, ts, kc, ks = [], [], 0, 0
    for e in eps:
        m, c = meta[e], caps[e]
        st = min(c, stop_step(score[e][1], score[e][0], th, 0.25 * c))
        tc.append(c / m["H"]); ts.append(st / m["H"])
        good = m["success"] and m["t_succ"] >= 0
        kc += bool(good and m["t_succ"] <= c); ks += bool(good and m["t_succ"] <= st)
    return {"n": len(eps), "n_success": sum(bool(meta[e]["success"]) for e in eps), "sum_cap": round(sum(tc), 3),
            "sum_stuck": round(sum(ts), 3), "kept_cap": kc, "kept_stuck": ks}


def stuck_threshold(eps, meta, caps, score, max_lost: float = 0.01) -> float:
    """Lowest threshold that loses at most max_lost of the successes the cap alone keeps. Exact on any score scale:
    a success is lost when a pair of queries between 25% of the cap and the success is above the threshold."""
    worst = []
    for e in eps:
        m, c = meta[e], caps[e]
        if not m["success"] or not 0 <= m["t_succ"] <= c:
            continue
        t, p = score[e]
        ok = (t[1:] >= 0.25 * c) & (t[1:] < m["t_succ"])
        worst.append(float(np.minimum(p[1:], p[:-1])[ok].max()) if ok.any() else -np.inf)
    worst.sort(reverse=True)
    return worst[int(max_lost * len(worst))] if worst else float("inf")


def stuck(a) -> None:
    """Cross-fit over seeds 1000-1039, threshold on out-of-fold scores. --score opens the test parts, each fold's
    model scored on its own (same scale as its threshold) and the sums averaged over folds."""
    import torch
    x, y, t, ep, meta, parts = _load(a.data)
    caps = task_caps(meta)
    x = np.concatenate([add_first_delta(x, ep, x.shape[1] - 17), (t / caps[ep])[:, None].astype(np.float32)], 1)
    seed, dev = np.array([m["seed"] for m in meta]), np.isin(parts, ["train", "tune"])
    q = dev[ep] & (y >= 0)
    x = np.clip((x - x[q].mean(0)) / (x[q].std(0) + 1e-6), -8, 8).astype(np.float32)
    oof, fold = np.full(len(y), -99.0, np.float32), []
    for f in range(N_FOLDS):
        hold = dev & (seed % N_FOLDS == f)
        tr = q & ~hold[ep]
        p = train_mix(torch, x[tr], (y[tr] == 2).astype(np.int64), None, None, a.steps, share=(176, 176))(x)
        oof[hold[ep]] = p[hold[ep]]
        fold.append(p)
    at = [np.flatnonzero(ep == e) for e in range(len(meta))]
    sc = lambda p: {e: (t[i], p[i]) for e, i in enumerate(at)}   # noqa: E731
    de = [e for e in range(len(meta)) if dev[e]]
    th = stuck_threshold(de, meta, caps, sc(oof))
    print("OOF", json.dumps({"th": round(th, 3), **stop_metrics(de, meta, caps, sc(oof), th)}), flush=True)
    if a.score:
        for part_ in ("test", "holdout_task"):
            eps = [e for e in range(len(meta)) if parts[e] == part_]
            r = [stop_metrics(eps, meta, caps, sc(p), th) for p in fold]
            print("SCORE", part_, json.dumps({k: round(float(np.mean([v[k] for v in r])), 3) for k in r[0]}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", required=True)
    b.add_argument("--run", nargs="+", required=True)
    b.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--report", default=None)
    f.add_argument("--steps", type=int, default=3000)
    g = sub.add_parser("fit2")
    g.add_argument("--data", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--steps", type=int, default=3000)
    c = sub.add_parser("score2")
    c.add_argument("--data", required=True)
    c.add_argument("--pred", required=True)
    c.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    e = sub.add_parser("demo")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--demos", type=int, default=200, help="per task")
    e.add_argument("--shard", type=int, default=0)
    e.add_argument("--nshards", type=int, default=1)
    h = sub.add_parser("fit3")
    h.add_argument("--data", required=True)
    h.add_argument("--demo", nargs="*", default=[])
    h.add_argument("--steps", type=int, default=2000)
    h.add_argument("--score", action="store_true")
    k = sub.add_parser("stuck")
    k.add_argument("--data", required=True)
    k.add_argument("--steps", type=int, default=2000)
    k.add_argument("--score", action="store_true")
    a = ap.parse_args()
    {"build": build, "fit": fit, "fit2": fit2, "score2": score2, "demo": cmd_demo, "fit3": fit3, "stuck": stuck}[a.cmd](a)


if __name__ == "__main__":
    main()
