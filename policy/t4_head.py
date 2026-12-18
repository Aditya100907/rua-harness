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
    a = ap.parse_args()
    {"build": build, "fit": fit}[a.cmd](a)


if __name__ == "__main__":
    main()
