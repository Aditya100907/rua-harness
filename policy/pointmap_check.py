"""Train/eval input check for point-map checkpoints (points_3d, points_3d_dist).

For a few training demos and frames: build the sample exactly as training does (CommandDataset over the
re-rendered depth store, the run's labels and its training depth noise, if any), and the input exactly as
evaluation does (simulator set to the demo's saved state at that frame, PolicyRunner._images and its
command from simulator truth). Reports, per camera, the mean absolute pixel difference and the valid-pixel
fractions, the text of both, the command points, and the action error of the checkpoint on both inputs
against the recorded actions (arm deltas, first 8 steps, raw units). Saves side-by-side PNGs.

    python -m policy.pointmap_check --ckpt CKPT --task OpenDrawer --episodes 0 1 --frames 0 40 --out DIR
Noise is turned off on both sides unless --noise is given (then each side draws its own noise).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="OpenDrawer")
    ap.add_argument("--episodes", nargs="+", type=int, default=None, help="default: first 2 training demos")
    ap.add_argument("--frames", nargs="+", type=int, default=[0, 40, 80])
    ap.add_argument("--n-eps", type=int, default=2, help="with no --episodes: this many training demos")
    ap.add_argument("--noise", default="", help="depth-noise level on both sides (default: none)")
    ap.add_argument("--out", default="pointmap_check")
    a = ap.parse_args()
    ck = Path(a.ckpt)
    cfg = json.loads((ck.parent / "config.json").read_text())
    if cfg.get("depth_dir"):
        os.environ["RUA_DEPTH"] = cfg["depth_dir"]
    os.environ["RUA_DEPTH_NOISE"] = a.noise
    from types import SimpleNamespace
    from dem import preprocess_images
    from policy import paths, sim
    from policy.data import RoboCasaDataset, load_norm_stats
    from policy.eval import PolicyRunner
    from policy.model import wrap_dataset
    stats = load_norm_stats(ck.parent / "norm_stats.json")
    eps_json = json.loads(Path(cfg["episodes_json"]).read_text()) if cfg.get("episodes_json") else None
    ds = RoboCasaDataset([a.task], cams=tuple(cfg["cams"]), norm_stats=stats, episodes=eps_json,
                         quantiles=cfg.get("quantiles", "dataset"))
    args = SimpleNamespace(**{**cfg, "format": cfg["format"]})
    for k, v in dict(labels_dir=None, point_noise_cm=0.0).items():
        if not hasattr(args, k):
            setattr(args, k, v)
    cds = wrap_dataset(ds, args)
    runner = PolicyRunner(str(ck), device="cpu")
    runner.depth_noise = a.noise
    ddir = paths.task_dir(a.task)
    env = sim.make_env(ddir, cams=sorted(set(runner.cams) | {"left", "right"}), size=256, depth=True)
    train_eps = sorted({int(e) for e in ds.index[:, 1]})
    eps = a.episodes if a.episodes is not None else train_eps[::max(1, len(train_eps) // a.n_eps)][:a.n_eps]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in eps:
        obs = sim.reset_to_episode(env, ddir, ep)
        instr = env.get_ep_meta().get("lang", "")
        cmd = runner.set_task(a.task, instr, env=env, cmd_opts={}, rng=np.random.default_rng(0))
        states = sim.episode_extras(ddir, ep)[0]
        for t in a.frames:
            hit = np.where((ds.index[:, 1] == ep) & (ds.index[:, 2] == t))[0]
            if not len(hit) or t >= len(states):
                continue
            i = int(hit[0])
            s = cds[i]
            env.sim.set_state_from_flattened(states[t])
            env.sim.forward()
            obs = env._get_observations(force_update=True)
            ev = runner._images(obs)
            tr = s["images"]
            true = ds.raw(i)["actions"]
            preds = {}
            for name, im in (("train_input", tr), ("eval_input", ev)):
                img = preprocess_images(im, size=256, device="cpu")[None]
                st = torch.as_tensor(s["state"])[None]
                extra = {"z0": torch.zeros(1, 16, 12)} if runner.z0 == "zero" else {}
                if "points" in s:
                    if name == "train_input":
                        extra["points"] = torch.as_tensor(s["points"])[None]
                    else:
                        from policy.commands_gt import points_tensor_input
                        extra["points"] = torch.as_tensor(points_tensor_input(runner.cmd, sim.state16(obs)))[None]
                runner.policy.set_instruction(s["text"] if name == "train_input" else cmd["text"])
                with torch.no_grad():
                    p = runner.policy.act(None, st, vis_tokens=runner.policy.encode_vision(img).float(), **extra)
                preds[name] = runner.quant[1].unnormalize(p[0].float().numpy())
            row = {"episode": ep, "frame": t, "text_train": s["text"], "text_eval": cmd["text"],
                   "state_err": float(np.abs(sim.state16(obs) - ds.tables[0]["states"][int(ds.index[i, 3])]).max())}
            for k, c in enumerate(runner.cams):
                d = np.abs(tr[k].astype(int) - ev[k].astype(int))
                row[f"{c}_mad"] = round(float(d.mean()), 2)
                row[f"{c}_zero_train"] = round(float((tr[k] == 0).all(-1).mean()), 3)
                row[f"{c}_zero_eval"] = round(float((ev[k] == 0).all(-1).mean()), 3)
            if "points" in s:
                from policy.commands_gt import points_tensor_input
                row["points_train"] = np.round(s["points"], 3).tolist()
                row["points_eval"] = np.round(points_tensor_input(runner.cmd, sim.state16(obs)), 3).tolist()
            for name, p in preds.items():
                row[f"mae_{name}"] = round(float(np.abs(p - true)[:8, 5:11].mean()), 4)
                row[f"nonarm_{name}"] = np.round(p[:8, [0, 1, 2, 3, 4, 11]].mean(0), 3).tolist()   # base, torso, mode, gripper
            row["nonarm_true"] = np.round(true[:8, [0, 1, 2, 3, 4, 11]].mean(0), 3).tolist()
            row["mae_mean_action"] = round(float(np.abs(ds.tables[0]["actions"].mean(0) - true)[:8, 5:11].mean()), 4)
            rows.append(row)
            print("CHECK", json.dumps(row), flush=True)
            import imageio
            if t == a.frames[0]:
                imageio.imwrite(out / f"{a.task}_ep{ep}_t{t}.png",
                                np.concatenate([np.concatenate(list(tr), 1), np.concatenate(list(ev), 1)], 0))
    env.close()
    (out / f"{a.task}.json").write_text(json.dumps(rows, indent=1))
    k = [r for r in rows]
    summ = {m: round(float(np.mean([r[m] for r in k])), 4) for m in ("mae_train_input", "mae_eval_input", "mae_mean_action")}
    print("SUMMARY", json.dumps({"ckpt": str(ck), "task": a.task, "noise": a.noise, "n": len(k), **summ}), flush=True)


if __name__ == "__main__":
    main()
