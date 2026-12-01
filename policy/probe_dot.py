"""PROPOSALS P-3: is the drawn dot readable from the policy's features, and does the output move with it?

    python -m policy.probe_dot --ckpt CKPT --out OUT.json [--train-eps 100 --test-eps 50]

Frozen checkpoint, CPU, demo frames of the 3 smoke tasks (left + wrist cameras, as trained). One green dot is drawn
on the LEFT image only (the wrist image is left as is, so every checkpoint is probed the same way). On pick-place
frames the red place dot is also drawn at its label point in every dotted condition, so only the green dot moves.
Features recorded per sample:
  v2   vision stage 2 of the left camera (stride 8, 256-d), 2 x 2 average-pooled to 16 x 16
  v3   vision stage 3 of the left camera (stride 16, 512-d): the 256 tokens the head reads
  h1, h4, h8   head hidden state after cross-attention blocks 1, 4 and 8 (16 chunk tokens x 768)
  and the predicted action chunk (regression head: z0 = 0, nfe = 1).
Conditions on ordinary frames: no dot; dot at the command point (label grasp point); dot at a uniform random pixel
(the same pixel for both radii); each dot at radius 4 (old mark) and 11 (P-2 mark).
Conditions on twin frames (PickPlaceCounterToCabinetTwin, frame <= half the grasp frame): dot on the true target vs on
the identical twin (body origins, both inside the left image); for a checkpoint trained with marks on every camera,
also both dots drawn on every camera as in training (output test only).

Probes: ridge regression in dual form on the flattened features, centred; alpha chosen on a held-out-episode split
of the probe train set; tested on the 50 held-out scenes per task (never in policy training).
  A   random-dot (u, v): R^2 and median pixel error; A_diff: the same on features minus the no-dot features
  A_tok  (v2, v3 only) per-token linear dot detector shared over the grid, location = best token: token accuracy,
      within one token, median pixel error (the flattened ridge needs many samples per grid cell; this does not)
  B   twin: is the dot on the target or on the twin (paired: does the target-dot sample score higher);
      baseline sees only the dot's pixel (u, v, u^2, v^2, uv)
  C   dot at the command point vs at a random pixel (same baseline)
Output test (cond_check style): mean |a - a'| over the 8 executed steps and dims 5:11, between conditions on the same
frame, divided by the spread of a across frames; twin: shift of the summed eef motion (dims 5:8, base frame, first 8
steps) along the target-to-twin direction when the dot moves from the target to the twin.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

LAYERS = ("v2", "v3", "h1", "h4", "h8")
HEAD_BLOCKS = {"h1": 0, "h4": 3, "h8": 7}
RADII = (4, 11)
TASKS = ("PickPlaceCounterToCabinet", "OpenDrawer", "TurnOnMicrowave")
TWIN = "PickPlaceCounterToCabinetTwin"
RUNS = Path("/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/runs")


# ------------------------------------------------------------------ probes
def _center(Xtr, Xte):
    mu = Xtr.mean(0, keepdims=True)
    a, b = Xtr - mu, Xte - mu
    s = np.sqrt((a ** 2).sum(1).mean()) + 1e-8
    return a / s, b / s


def ridge_dual(Xtr, Ytr, Xte, groups, alphas=(1e-3, 1e-2, 1e-1, 1, 10, 100)):
    """Ridge on centred, scaled X (n << d), dual form. Alpha chosen on a 25% held-out group split. -> predictions."""
    Xtr, Xte = _center(Xtr.astype(np.float32), Xte.astype(np.float32))
    Ytr = np.asarray(Ytr, np.float64)
    ym = Ytr.mean(0)
    ug = np.unique(groups)
    rng = np.random.default_rng(0)
    val_g = set(rng.choice(ug, max(1, len(ug) // 4), replace=False).tolist())
    va = np.array([g in val_g for g in groups])
    K_aa = (Xtr[~va] @ Xtr[~va].T).astype(np.float64)
    K_ba = (Xtr[va] @ Xtr[~va].T).astype(np.float64)
    w, V = np.linalg.eigh(K_aa)
    ya = Ytr[~va] - Ytr[~va].mean(0)
    Vy = V.T @ ya
    best, best_err = alphas[0], np.inf
    for a in alphas:
        dual = V @ (Vy / (w + a)[:, None])
        err = ((K_ba @ dual + Ytr[~va].mean(0) - Ytr[va]) ** 2).mean()
        if err < best_err:
            best, best_err = a, err
    K = (Xtr @ Xtr.T).astype(np.float64)
    dual = np.linalg.solve(K + best * np.eye(len(K)), Ytr - ym)
    return (Xte @ Xtr.T).astype(np.float64) @ dual + ym, best


def token_probe(Ftr, uv_tr, Fte, uv_te, groups, C, alphas=(1e-2, 1, 100, 1e4)):
    """Per-token linear probe (weights shared over the 16 x 16 grid): ridge from each token's C features to
    "this token holds the dot centre" (1) or not (0); the predicted location is the best-scoring token.
    -> (median pixel error of the token centre, fraction with the right token, fraction within one token)."""
    def toks(Fx):
        return Fx.reshape(len(Fx), C, 256).transpose(0, 2, 1)          # [n, 256, C]

    def target(uv):
        cell = (np.clip(uv[:, 1] // 16, 0, 15) * 16 + np.clip(uv[:, 0] // 16, 0, 15)).astype(int)
        y = np.zeros((len(uv), 256))
        y[np.arange(len(uv)), cell] = 1.0
        return y, cell

    def gram(Fx, y, rows):
        G, b, mu, n = np.zeros((C + 1, C + 1)), np.zeros(C + 1), None, 0
        for i in range(0, len(rows), 256):
            T = toks(Fx[rows[i:i + 256]]).astype(np.float64).reshape(-1, C)
            T = np.c_[T, np.ones(len(T))]
            G += T.T @ T
            b += T.T @ y[rows[i:i + 256]].reshape(-1)
        return G, b

    def predict(w, Fx):
        sc = np.concatenate([np.c_[toks(Fx[i:i + 256]).astype(np.float64).reshape(-1, C),
                                   np.ones(min(256, len(Fx) - i) * 256)] @ w for i in range(0, len(Fx), 256)])
        return sc.reshape(len(Fx), 256).argmax(1)

    ytr, _ = target(uv_tr)
    ug = np.unique(groups)
    val_g = set(np.random.default_rng(0).choice(ug, max(1, len(ug) // 4), replace=False).tolist())
    va = np.array([g in val_g for g in groups])
    G, b = gram(Ftr, ytr, np.where(~va)[0])
    _, cva = target(uv_tr[va])
    best, best_acc = alphas[0], -1
    for a in alphas:
        w = np.linalg.solve(G + a * np.diag(np.r_[np.ones(C), 0]), b)
        acc = np.mean(predict(w, Ftr[va]) == cva)
        if acc > best_acc:
            best, best_acc = a, acc
    G, b = gram(Ftr, ytr, np.arange(len(Ftr)))
    w = np.linalg.solve(G + best * np.diag(np.r_[np.ones(C), 0]), b)
    pc = predict(w, Fte)
    _, cte = target(uv_te)
    ctr = np.stack([pc % 16 * 16 + 8, pc // 16 * 16 + 8], 1)
    d_tok = np.maximum(np.abs(pc % 16 - cte % 16), np.abs(pc // 16 - cte // 16))
    return dict(med_px=float(np.median(np.linalg.norm(ctr - uv_te, axis=1))), token_acc=float(np.mean(pc == cte)),
                within1=float(np.mean(d_tok <= 1)), alpha=best)


def r2(pred, y):
    y = np.asarray(y, np.float64)
    return float(np.mean(1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)))


def pix_basis(uv):
    u, v = np.asarray(uv, np.float64).T / 256.0
    return np.stack([u, v, u * u, v * v, u * v], 1)


# ------------------------------------------------------------------ model
class Extractor:
    def __init__(self, pol):
        self.pol, self.h = pol, {}
        for name, i in HEAD_BLOCKS.items():
            pol.head.blocks[i].register_forward_hook(lambda m, inp, out, name=name: self.h.__setitem__(name, out))

    @torch.no_grad()
    def __call__(self, imgs, states, texts):
        """imgs [B, K, H, W, 3] uint8 (camera 0 = left) -> (features dict of fp16 arrays, actions [B, 16, 12])."""
        from dem import preprocess_images
        pol = self.pol
        x = torch.stack([preprocess_images(im, size=256) for im in imgs])
        B, K = x.shape[:2]
        enc = pol.vision
        out = enc.model(pixel_values=enc.normalize(x.reshape(B * K, *x.shape[2:])), output_hidden_states=True)
        h3, h2 = out.hidden_states[3], out.hidden_states[2]
        vis = h3.flatten(2).transpose(1, 2).reshape(B, K * h3.shape[2] * h3.shape[3], h3.shape[1])
        v3 = h3.reshape(B, K, *h3.shape[1:])[:, 0]
        v2 = torch.nn.functional.avg_pool2d(h2.reshape(B, K, *h2.shape[1:])[:, 0], 2)
        if not getattr(self, "_checked", False):     # our tokens must equal what the policy itself computes
            ref = pol.encode_vision(x[:2])
            assert torch.allclose(ref, vis[:2], atol=1e-4), float((ref - vis[:2]).abs().max())
            self._checked = True
        st = torch.as_tensor(np.stack(states))
        act = pol.act(None, st, texts=list(texts), vis_tokens=vis, z0=torch.zeros(B, 16, 12), nfe=1)
        f = {"v2": v2.flatten(1), "v3": v3.flatten(1)}
        f.update({k: self.h[k].flatten(1) for k in HEAD_BLOCKS})
        return {k: v.float().numpy().astype(np.float16) for k, v in f.items()}, act.float().numpy()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-eps", type=int, default=150, help="probe-train episodes per task (policy-train episodes)")
    ap.add_argument("--test-eps", type=int, default=50, help="held-out scenes per task (max 50)")
    ap.add_argument("--frames-train", type=int, default=3)
    ap.add_argument("--frames-test", type=int, default=3)
    ap.add_argument("--twin-train", type=int, default=200)
    ap.add_argument("--rand-per-frame", type=int, default=3, help="random-dot samples per frame (probe A)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--analyze-only", action="store_true", help="reuse the features saved next to --out")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()
    from policy import paths
    from policy.data import RoboCasaDataset, load_norm_stats, task_quantiles
    from policy.extract_frames import FrameStore
    from policy.label_commands import load_labels
    from policy.model import load_policy
    from policy.variants import base_to_pixel, draw_points, world_to_base
    from policy import twin_data

    ck = Path(a.ckpt)
    cache = Path(a.out).with_suffix("")
    cache = cache.parent / (cache.name + "_feats")
    if a.analyze_only:
        meta = json.loads((cache / "meta.json").read_text())
        F = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in LAYERS}
        A_raw = np.load(cache / "actions.npy")
        res = probes(meta, F, A_raw)
        res.update(json.loads((cache / "info.json").read_text()))
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("PROBE", json.dumps(res["summary"]), flush=True)
        return
    cfg = json.loads((ck.parent / "config.json").read_text())
    stats = load_norm_stats(ck.parent / "norm_stats.json")
    fmt = cfg.get("format", "sentence")
    cams = tuple(cfg.get("cams", ["left", "wrist"]))
    assert cams[0] == "left", cams
    pol = load_policy(str(ck)).eval()
    ex = Extractor(pol)
    # test-time command points: the checkpoint's own labels (old hindsight labels for the old points_2d run);
    # the sentence control uses the test-time (centre) labels
    lab_dir = Path(cfg.get("labels_dir") or (paths.frames_base().parent / "labels"))
    if fmt == "sentence":
        lab_dir = paths.BOUCHET_SCRATCH / "labels_center"
    labels = {t: {lb["episode"]: lb for lb in load_labels(t, lab_dir)} for t in TASKS}
    ds = RoboCasaDataset(list(TASKS), cams=cams, norm_stats=stats)
    offs = np.concatenate([[0], np.cumsum([len(tb["states"]) for tb in ds.tables])])
    tr_split = json.loads((RUNS / "smoke_train_minus50.json").read_text())
    ho_split = json.loads((RUNS / "smoke_heldout50.json").read_text())
    rng = np.random.default_rng(a.seed)

    def text_for(task, ep, s):
        return s["text"] if fmt == "sentence" else labels[task][ep]["kv_text"]

    def dots(img, grasp_uv, place_uv, r):
        return draw_points(img, [grasp_uv, place_uv], r=r)

    meta, acts, feats = [], [], {k: [] for k in LAYERS}
    pending = []

    def flush():
        if not pending:
            return
        f, ac = ex([p[0] for p in pending], [p[1] for p in pending], [p[2] for p in pending])
        for k in LAYERS:
            feats[k].append(f[k])
        acts.append(ac)
        meta.extend(p[3] for p in pending)
        pending.clear()

    def add(imgs, state, text, m):
        pending.append((imgs, state, text, m))
        if len(pending) >= a.batch:
            flush()

    # ---- ordinary frames
    fid = 0
    for ti, task in enumerate(TASKS):
        tb = ds.tables[ti]
        _, qa = task_quantiles(stats, task)
        tr_eps = rng.choice(sorted(tr_split[task]), a.train_eps, replace=False)
        te_eps = sorted(ho_split[task])[:a.test_eps]
        for split, eps, nf in (("train", tr_eps, a.frames_train), ("test", te_eps, a.frames_test)):
            for ep in eps:
                ep = int(ep)
                n = int(tb["lens"][ep])
                lb = labels[task][ep]
                for t in sorted(rng.choice(n, min(nf, n), replace=False)):
                    i = int(offs[ti] + tb["starts"][ep] + t)
                    s = ds[i]
                    assert s["episode"] == ep and s["frame"] == t
                    state_raw = tb["states"][int(tb["starts"][ep]) + int(t)]
                    g = base_to_pixel(world_to_base(np.asarray(lb["grasp_world"]), state_raw), "left")
                    pl = lb.get("place_world")
                    p = base_to_pixel(world_to_base(np.asarray(pl), state_raw), "left") if pl is not None else None
                    g_ok = g[2] > 0 and 4 <= g[0] < 252 and 4 <= g[1] < 252
                    rnd = rng.uniform(8, 248, (a.rand_per_frame, 2))
                    base = dict(kind="ord", task=task, ep=ep, t=int(t), split=split, frame=fid)
                    text = text_for(task, ep, s)
                    add(s["images"], s["state"], text, dict(base, cond="none", r=0, u=-1.0, v=-1.0))
                    for r in RADII:
                        if g_ok:
                            im = s["images"].copy()
                            im[0] = dots(im[0], g, p, r)
                            add(im, s["state"], text, dict(base, cond="cmd", r=r, u=float(g[0]), v=float(g[1])))
                        for k, (ru, rv) in enumerate(rnd):     # "rand" pairs with "cmd"; the extras feed probe A
                            im = s["images"].copy()
                            im[0] = dots(im[0], (ru, rv, 1.0), p, r)
                            add(im, s["state"], text, dict(base, cond="rand" if k == 0 else "rand_extra", r=r,
                                                           u=float(ru), v=float(rv)))
                    fid += 1
        print(f"[{time.time() - t0:.0f}s] {task}: {fid} frames", flush=True)

    # ---- twin frames (dot on the true target vs on the identical twin)
    tmeta = twin_data.load_meta()
    tstore = FrameStore(TWIN, list(cams))
    src = "PickPlaceCounterToCabinet"
    ti = TASKS.index(src)
    tb = ds.tables[ti]
    tw_test = json.loads((RUNS / "twin_heldout50.json").read_text())[TWIN]
    tw_train_pool = [e for e in sorted(tr_split[src]) if tmeta.get(e, {}).get("has_twin")]
    tw_train = rng.choice(tw_train_pool, min(a.twin_train, len(tw_train_pool)), replace=False)
    all_cams = bool(cfg.get("mark_all_cams"))
    pms = None
    if all_cams:
        import os
        os.environ.setdefault("RUA_DEPTH", cfg.get("depth_dir") or str(paths.BOUCHET_SCRATCH / "depth3"))
        from policy.rerender import PointMapStore
        from simlib.camera import world_to_pixel
        pms = PointMapStore()
    n_twin = 0
    for split, eps in (("train", tw_train), ("test", tw_test)):
        for ep in eps:
            ep = int(ep)
            m = tmeta.get(ep)
            if not m or not m.get("has_twin"):
                continue
            src_ep = int(m.get("source_episode", ep))
            lb = labels[src][src_ep]
            n = int(tb["lens"][src_ep])
            gf = int(lb.get("grasp_frame") or n // 3)
            frames = [0] + ([int(rng.integers(1, max(2, gf // 2)))] if gf >= 4 else [])
            for t in frames:
                gidx = int(tb["starts"][src_ep]) + t
                s = ds[int(offs[ti] + gidx)]
                imgs = np.stack([tstore.get(c, gidx) for c in cams])
                state_raw = tb["states"][gidx]
                tgt_w, twn_w = np.asarray(m["target_pos0"]), np.asarray(m["twin_pos"])
                tgt_b, twn_b = world_to_base(tgt_w, state_raw), world_to_base(twn_w, state_raw)
                ug, ut = base_to_pixel(tgt_b, "left"), base_to_pixel(twn_b, "left")
                if not all(q[2] > 0 and 4 <= q[0] < 252 and 4 <= q[1] < 252 for q in (ug, ut)):
                    continue
                pl = lb.get("place_world")
                p = base_to_pixel(world_to_base(np.asarray(pl), state_raw), "left") if pl is not None else None
                text = text_for(src, src_ep, s)
                d = twn_b - tgt_b
                base = dict(kind="twin", task=TWIN, ep=ep, t=int(t), split=split, frame=fid,
                            dir=(d / (np.linalg.norm(d) + 1e-9)).tolist())
                for r in RADII:
                    for cond, q in (("target", ug), ("twin", ut)):
                        im = imgs.copy()
                        im[0] = dots(im[0], q, p, r)
                        add(im, s["state"], text, dict(base, cond=cond, r=r, u=float(q[0]), v=float(q[1])))
                if all_cams:     # as trained: both dots on every camera, projected with the saved camera poses
                    try:
                        r = int(cfg.get("mark_radius") or 4)
                        for cond, gw in (("target_all", tgt_w), ("twin_all", twn_w)):
                            im = imgs.copy()
                            for k, c in enumerate(cams):
                                Kc, Tc = pms.camera(src, src_ep, t, c, frame="world")
                                uv = []
                                for w in (gw, pl):
                                    if w is None:
                                        uv.append(None)
                                        continue
                                    (u, v), z = world_to_pixel(np.asarray(w), Kc, Tc)
                                    uv.append((u, v, z))
                                im[k] = draw_points(im[k], uv, r=r)
                            add(im, s["state"], text, dict(base, cond=cond, r=r, u=-1.0, v=-1.0))
                    except Exception as e:      # camera poses missing: drop the all-camera conditions, keep the rest
                        print("all-cams drawing failed, disabled:", repr(e), flush=True)
                        all_cams = False
                fid += 1
                n_twin += 1
    flush()
    print(f"[{time.time() - t0:.0f}s] twin frames {n_twin}; samples {len(meta)}", flush=True)
    F = {k: np.concatenate(v) for k, v in feats.items()}
    A = np.concatenate(acts)
    # unnormalize actions per task
    A_raw = A.copy()
    for task in TASKS + (TWIN,):
        _, qa = task_quantiles(stats, paths.source_task(task))
        rows = [i for i, mm in enumerate(meta) if mm["task"] == task]
        if rows:
            A_raw[rows] = qa.unnormalize(A[rows])
    info = dict(ckpt=str(ck), format=fmt, mark_radius=cfg.get("mark_radius") or 4, mark_all_cams=all_cams,
                labels_dir=str(lab_dir), n_samples=len(meta), n_twin_frames=n_twin,
                extract_seconds=round(time.time() - t0), feature_dims={k: int(v.shape[1]) for k, v in F.items()})
    cache.mkdir(parents=True, exist_ok=True)       # features kept for re-analysis (scratch-sized: fp16)
    for k, v in F.items():
        np.save(cache / f"{k}.npy", v)
    np.save(cache / "actions.npy", A_raw)
    (cache / "meta.json").write_text(json.dumps(meta))
    (cache / "info.json").write_text(json.dumps(info))
    res = probes(meta, F, A_raw)
    res.update(info, seconds=round(time.time() - t0))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    np.savez_compressed(Path(a.out).with_suffix(".npz"), actions=A_raw,
                        meta=np.array([json.dumps(mm) for mm in meta]))
    print("PROBE", json.dumps(res["summary"]), flush=True)


def probes(meta, F, A):
    import pandas as pd
    M = pd.DataFrame(meta)
    M["g"] = M.task.astype("category").cat.codes.astype(np.int64) * 100000 + M.ep.astype(np.int64)    # scene id for the alpha split

    def idx(kind, cond, r=None, split=None):
        q = (M.kind == kind) & (M.cond == cond)
        if r is not None and cond != "none":
            q &= M.r == r
        if split is not None:
            q &= M.split == split
        return M[q]

    def by_frame(df):
        return dict(zip(df.frame.values, df.index.values))

    out = {"A": {}, "A_diff": {}, "A_tok": {}, "B": {}, "C": {}, "output": {}}
    none = by_frame(idx("ord", "none"))
    for r in RADII:
        # A: random-dot location (and transfer to the command-point dot)
        tr = M[(M.kind == "ord") & M.cond.isin(["rand", "rand_extra"]) & (M.r == r) & (M.split == "train")]
        te = M[(M.kind == "ord") & M.cond.isin(["rand", "rand_extra"]) & (M.r == r) & (M.split == "test")]
        cte = idx("ord", "cmd", r, "test")
        ytr, yte = tr[["u", "v"]].values, te[["u", "v"]].values
        for L in LAYERS:
            pred, alpha = ridge_dual(F[L][tr.index], ytr, F[L][np.r_[te.index, cte.index]], tr.g.values)
            pr, pc = pred[:len(te)], pred[len(te):]
            out["A"].setdefault(L, {})[r] = dict(
                r2=r2(pr, yte), med_px=float(np.median(np.linalg.norm(pr - yte, axis=1))),
                cmd_med_px=float(np.median(np.linalg.norm(pc - cte[["u", "v"]].values, axis=1))),
                alpha=alpha, n_train=len(tr), n_test=len(te))
            ntr = [none[f] for f in tr.frame]
            nte = [none[f] for f in te.frame]
            Xtr = F[L][tr.index].astype(np.float32) - F[L][ntr].astype(np.float32)
            Xte = F[L][te.index].astype(np.float32) - F[L][nte].astype(np.float32)
            pred, _ = ridge_dual(Xtr, ytr, Xte, tr.g.values)
            out["A_diff"].setdefault(L, {})[r] = dict(
                r2=r2(pred, yte), med_px=float(np.median(np.linalg.norm(pred - yte, axis=1))))
        for L, C in (("v2", 256), ("v3", 512)):
            out["A_tok"].setdefault(L, {})[r] = token_probe(F[L][tr.index], tr[["u", "v"]].values, F[L][te.index],
                                                           te[["u", "v"]].values, tr.g.values, C)
        # B: target vs twin; C: command point vs random pixel. Paired frames only.
        for key, kind, pos, neg in (("B", "twin", "target", "twin"), ("C", "ord", "cmd", "rand")):
            sel = M[(M.kind == kind) & M.cond.isin([pos, neg]) & (M.r == r)]
            cnt = sel.groupby("frame").cond.nunique()
            sel = sel[sel.frame.isin(cnt[cnt == 2].index)]
            tr, te = sel[sel.split == "train"], sel[sel.split == "test"]
            ytr = np.where(tr.cond == pos, 1.0, -1.0)
            yte = np.where(te.cond == pos, 1.0, -1.0)
            rows = {}
            for L in LAYERS + ("pixel_only",):
                if L == "pixel_only":     # the same ridge classifier on the dot's pixel alone
                    Xa, Xb = pix_basis(tr[["u", "v"]].values), pix_basis(te[["u", "v"]].values)
                else:
                    Xa, Xb = F[L][tr.index], F[L][te.index]
                sc = ridge_dual(Xa, ytr[:, None], Xb, tr.g.values)[0][:, 0]
                tt = te.assign(sc=sc).pivot_table(index="frame", columns="cond", values="sc")
                rows[L] = dict(acc=float(np.mean(np.sign(sc) == yte)), paired_acc=float(np.mean(tt[pos] > tt[neg])),
                               n_test_frames=int(len(tt)), n_train=int(len(tr)))
            out[key][r] = rows
    # output test: does the action chunk change when only the dot moves?
    act8 = A[:, :8, 5:11]
    for kind, refc, pairs in (("ord", "none", [("cmd", "rand"), ("cmd", "none"), ("rand", "none")]),
                              ("twin", "target", [("target", "twin"), ("target_all", "twin_all")])):
        ref = M[(M.kind == kind) & (M.cond == refc)]
        if refc == "target":
            ref = ref[ref.r == RADII[0]]
        spread = float(act8[ref.index].std(0).mean())
        out["output"][f"{kind}:spread_across_frames"] = spread
        for c1, c2 in pairs:
            for r in sorted(M[(M.kind == kind) & (M.cond == c1)].r.unique()):
                m1, m2 = by_frame(idx(kind, c1, r)), by_frame(idx(kind, c2, r))
                fr = sorted(set(m1) & set(m2))
                if not fr:
                    continue
                j1, j2 = [m1[f] for f in fr], [m2[f] for f in fr]
                d = np.abs(act8[j1] - act8[j2]).mean((1, 2))
                row = dict(mean_abs=float(d.mean()), ratio_to_spread=float(d.mean() / spread), n_frames=len(fr))
                if kind == "twin":
                    s1, s2 = A[j1, :8, 5:8].sum(1), A[j2, :8, 5:8].sum(1)
                    dirs = np.stack([np.asarray(M.loc[j, "dir"]) for j in j1])
                    shift = ((s2 - s1) * dirs).sum(1)
                    row.update(shift_toward_dot=float(shift.mean()), shift_sem=float(shift.std() / np.sqrt(len(shift))),
                               frac_shift_pos=float((shift > 0).mean()),
                               mean_norm_motion=float(np.linalg.norm(s1, axis=1).mean()))
                out["output"][f"{kind}:{c1}_vs_{c2}:r{r}"] = row
    summary = {}
    for r in RADII:
        for L in ("v3", "h8"):
            summary[f"A_r2_{L}_r{r}"] = round(out["A"][L][r]["r2"], 3)
        for L in ("v3", "h8", "pixel_only"):
            summary[f"B_paired_{L}_r{r}"] = round(out["B"][r][L]["paired_acc"], 3)
        summary[f"C_acc_h8_r{r}"] = round(out["C"][r]["h8"]["acc"], 3)
        summary[f"Atok_v3_within1_r{r}"] = round(out["A_tok"]["v3"][r]["within1"], 3)
    out["summary"] = summary
    return out


if __name__ == "__main__":
    main()
