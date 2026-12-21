"""System table cost (Adi, Dec 20): per-call latency and parameter counts, ours and GR00T N1.5, same GPU.

  ours:  python -m policy.latency_bench ours --ckpt A.pt [B.pt ...] --pointer P.pt --obs-out obs.npz --out ours.json
         (builds one RoboCasa scene, saves its observation for the GR00T side, times runner.act and pointer.point)
  groot: <groot env python> policy/latency_bench.py groot --model-path M --obs obs.npz --out groot.json

Timing: warm-up calls first, then N timed calls with torch.cuda.synchronize around each. Per action = per call /
actions executed per call (ours 8, GR00T 16). Parameters: every top-level child module, with the frozen share.
GR00T is timed in-process (no socket), so both sides are the model call alone.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


def params(module) -> dict:
    out = {"total": sum(p.numel() for p in module.parameters()),
           "frozen": sum(p.numel() for p in module.parameters() if not p.requires_grad)}
    out["children"] = {n: sum(p.numel() for p in m.parameters()) for n, m in module.named_children()}
    return out


def timed(fn, n: int, warm: int, torch) -> dict:
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts = np.asarray(ts) * 1000
    return {"n": n, "ms_median": round(float(np.median(ts)), 2), "ms_p90": round(float(np.percentile(ts, 90)), 2),
            "ms_mean": round(float(ts.mean()), 2)}


def cmd_ours(a) -> None:
    import torch
    from policy import sim
    from policy.eval import PolicyRunner
    from policy.pointer import Pointer
    from policy import ladder
    env = ladder.make_env(a.task, ["left", "right", "wrist"], depth=True)
    env.rng = np.random.default_rng(1000)
    obs = env.reset()
    imgs = sim.images(obs, ["left", "right", "wrist"])
    np.savez(a.obs_out, images=np.stack(imgs), state16=sim.state16(obs), cams=np.array(["left", "right", "wrist"]),
             text=np.array(env.get_ep_meta().get("lang", "")))
    res = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "task": a.task, "policies": {}}
    for ck in a.ckpt:
        r = PolicyRunner(ck, device="cuda")
        r.set_task(a.task, env.get_ep_meta().get("lang", ""), env=env, rng=np.random.default_rng(1007))
        r.env = env
        t = timed(lambda: r.act(obs), a.n, a.warm, torch)
        t["ms_per_action"] = round(t["ms_median"] / a.execute, 3)
        res["policies"][ck] = {"format": r.format, "timing": t, "params": params(r.policy)}
        del r
        torch.cuda.empty_cache()
    if a.pointer:
        p = Pointer(a.pointer, device="cuda")
        text = "skill open object drawer"
        t = timed(lambda: p.point({c: im for c, im in zip(["left", "right", "wrist"], imgs)}, text, "grasp"),
                  a.n_pointer, 3, torch)
        res["pointer"] = {"timing_text_cached": t, "params": {"head": params(p.head), "backbones": params(p.bb)}}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def cmd_groot(a) -> None:
    import sys
    import torch
    sys.path.insert(0, a.repo)
    from policy.groot import build_obs, load_groot
    d = np.load(a.obs)
    obs = build_obs(d["images"], [str(c) for c in d["cams"]], d["state16"], str(d["text"]))
    predict = load_groot(a.model_path)
    pol = getattr(predict, "policy", None)
    t = timed(lambda: predict(0, obs), a.n, a.warm, torch)
    t["ms_per_action"] = round(t["ms_median"] / a.execute, 3)
    res = {"gpu": torch.cuda.get_device_name(0), "timing": t}
    model = getattr(pol, "model", None)
    if model is not None:
        res["params"] = params(model)
        res["params"]["grandchildren"] = {f"{n}.{m2}": sum(p.numel() for p in c2.parameters())
                                          for n, c in model.named_children() for m2, c2 in c.named_children()}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("ours", "groot"))
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--pointer", default="")
    ap.add_argument("--task", default="OpenDrawer")
    ap.add_argument("--obs-out", default="latency_obs.npz")
    ap.add_argument("--obs", default="latency_obs.npz")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-pointer", type=int, default=30)
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (cmd_ours if a.cmd == "ours" else cmd_groot)(a)


if __name__ == "__main__":
    main()
