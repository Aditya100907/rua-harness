"""Self-improvement data: the policy's own successful rollouts as extra training demos (STANDING_ORDERS,
"More avenues" item 4).

Two steps.

collect: run a checkpoint on new seeds (never the evaluation seeds 1000-1099) with the evaluation's own loop
(policy.eval PolicyRunner, chunk of 16, execute 8, determinism fix), recording for every simulator step the
camera images (dataset orientation, 256 px, JPEG q95 as the frame store), the 16-number state and the action
actually executed (LeRobot order, gripper and base-mode snapped to -1/+1 as the env receives them and as the
dataset stores them). Successful episodes are saved as one npz each; every episode gets a CSV row.

    python -m policy.self_collect collect --ckpt CK --task OpenDrawer --seed0 5000 --episodes 120 \
        --shard 0 --nshards 12 --out $SCR/selfimprove_raw/r1

build: turn the saved successes into a virtual task that RoboCasaDataset reads like a stock task:
    <RUA_DATA>/selfimprove/<Task>__self_<tag>/lerobot/{data/chunk-000/episode_*.parquet, meta/*}
    <RUA_FRAMES>/<Task>__self_<tag>/{left,right,wrist}.bin|.idx.npy|DONE
(paths.self_task_dir; train.py --self-tasks). Episodes are taken in seed order, up to --max.

    python -m policy.self_collect build --raw $SCR/selfimprove_raw/r1 --task OpenDrawer --tag r1 --max 200
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

from policy import paths, sim

REC_CAMS = ("left", "right", "wrist")
EVAL_SEEDS = range(1000, 1100)


def snap(a: np.ndarray) -> np.ndarray:
    """LeRobot-order actions with gripper_close and control_mode snapped to -1/+1 (what the env executes)."""
    a = np.asarray(a, np.float64).copy()
    for k in ("gripper_close", "control_mode"):
        s, _ = sim.LEROBOT_ACTION[k]
        a[..., s] = np.where(a[..., s] > 0, 1.0, -1.0)
    return a


def pack_jpegs(frames: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    off = np.zeros(len(frames) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in frames])
    return np.frombuffer(b"".join(frames), np.uint8), off


def save_episode(path: Path, states, actions, jpegs: dict, instr: str, seed: int, task: str) -> None:
    arrs = {}
    for c, fr in jpegs.items():
        arrs[f"{c}_bytes"], arrs[f"{c}_off"] = pack_jpegs(fr)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, states=np.asarray(states), actions=np.asarray(actions), instr=np.asarray(instr),
             seed=np.asarray(seed), task=np.asarray(task), **arrs)
    tmp.rename(path)


def load_episode(path: Path) -> dict:
    z = np.load(path)
    out = {k: z[k] for k in ("states", "actions")}
    out["instr"], out["seed"], out["task"] = str(z["instr"]), int(z["seed"]), str(z["task"])
    out["jpegs"] = {}
    for c in REC_CAMS:
        if f"{c}_bytes" in z:
            b, off = z[f"{c}_bytes"], z[f"{c}_off"]
            out["jpegs"][c] = [b[off[i]:off[i + 1]].tobytes() for i in range(len(off) - 1)]
    return out


def collect(args) -> None:
    import torch
    from policy.eval import PolicyRunner
    from policy.extract_frames import encode_jpeg
    seeds = [args.seed0 + i for i in range(args.shard, args.episodes, args.nshards)]
    bad = [s for s in seeds if s in EVAL_SEEDS]
    if bad:
        raise SystemExit(f"seeds {bad[:5]} are evaluation seeds (1000-1099); pick --seed0 outside them")
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runner = PolicyRunner(args.ckpt, device=dev)
    ck = Path(args.ckpt)
    out = Path(args.out) / args.task
    out.mkdir(parents=True, exist_ok=True)
    ds = paths.task_dir(args.task)
    H = paths.horizon(args.task)
    env = sim.make_env(ds, cams=sorted(set(runner.cams) | set(REC_CAMS)), size=256)
    csv_p = out / f"shard{args.shard}.csv"
    new = not csv_p.exists()
    f = open(csv_p, "a", newline="")
    cols = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens",
            "cost_usd", "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction", "saved"]
    w = csv.DictWriter(f, fieldnames=cols)
    if new:
        w.writeheader()
    done = {int(r["seed"]) for r in csv.DictReader(open(csv_p))} if not new else set()
    commit = paths.code_commit()
    for seed in seeds:
        if seed in done:
            continue
        t0 = time.time()
        torch.manual_seed(seed)
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        instr = env.get_ep_meta().get("lang", "")
        runner.set_task(args.task, instr, env=env, rng=np.random.default_rng(seed + 7))
        states, actions, jpegs = [], [], {c: [] for c in REC_CAMS}
        success, t = False, 0
        while t < H and not success:
            chunk = snap(np.asarray(runner.act(obs))[:args.execute])
            for a_lr, a_env in zip(chunk, sim.lerobot_to_env_action(chunk)):
                states.append(sim.state16(obs))
                actions.append(a_lr)
                for c, im in zip(REC_CAMS, sim.images(obs, list(REC_CAMS))):
                    jpegs[c].append(encode_jpeg(im, 95))
                obs, _, _, _ = env.step(a_env)
                t += 1
                if env._check_success():
                    success = True
                    break
                if t >= H:
                    break
        saved = ""
        if success:
            p = out / f"seed{seed:06d}.npz"
            save_episode(p, states, actions, jpegs, instr, seed, args.task)
            saved = p.name
        row = dict(task=args.task, episode=seed - args.seed0, seed=seed, success=int(success),
                   seconds=round(time.time() - t0, 2), llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0,
                   code_commit=commit, checkpoint_step=int(ck.stem.split("_")[-1]), format=runner.format,
                   run_id=ck.parent.name, steps=t, instruction=instr, saved=saved)
        w.writerow(row)
        f.flush()
        print(json.dumps({k: row[k] for k in ("task", "seed", "success", "steps", "seconds")}), flush=True)
    env.close()
    f.close()


def build(raw: Path, task: str, tag: str, max_eps: int, data_base: Path | None = None,
          frames_base: Path | None = None) -> dict:
    """Write saved successes as the virtual task `<task>__self_<tag>`. Returns a summary."""
    name = paths.self_task_name(task, tag)
    # raw/<task>/ or raw/<block>/<task>/ (self_collect_array.sbatch writes one folder per block), seed order
    files = sorted(set(Path(raw).glob(f"{task}/seed*.npz")) | set(Path(raw).glob(f"*/{task}/seed*.npz")),
                   key=lambda p: p.name)[:max_eps]
    if not files:
        raise SystemExit(f"no saved successes under {raw}/{task}")
    ds = paths.self_task_dir(name, data_base)
    fr = Path(frames_base or paths.frames_base()) / name
    for d in (ds, fr):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} exists and is not empty; pick a new --tag (data is never overwritten)")
    (ds / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (ds / "meta").mkdir(parents=True, exist_ok=True)
    fr.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    texts: dict[str, int] = {}
    episodes, seeds = [], []
    bins = {c: open(fr / f"{c}.bin.tmp", "wb") for c in REC_CAMS}
    offs = {c: [0] for c in REC_CAMS}
    for ep, p in enumerate(files):
        e = load_episode(p)
        n = len(e["states"])
        ti = texts.setdefault(e["instr"], len(texts))
        pd.DataFrame({"observation.state": list(e["states"].astype(np.float64)),
                      "action": list(e["actions"].astype(np.float64)),
                      "annotation.human.task_description": np.full(n, ti, np.int64),
                      "frame_index": np.arange(n), "episode_index": np.full(n, ep)}
                     ).to_parquet(ds / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        for c in REC_CAMS:
            assert len(e["jpegs"][c]) == n, f"{p}: {c} has {len(e['jpegs'][c])} frames, {n} states"
            for b in e["jpegs"][c]:
                bins[c].write(b)
                offs[c].append(offs[c][-1] + len(b))
        episodes.append({"episode_index": ep, "length": n, "seed": e["seed"]})
        seeds.append(e["seed"])
    for c in REC_CAMS:
        bins[c].close()
        (fr / f"{c}.bin.tmp").rename(fr / f"{c}.bin")
        np.save(fr / f"{c}.idx.npy", np.asarray(offs[c], np.int64))
    with open(ds / "meta" / "episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in episodes)
    with open(ds / "meta" / "tasks.jsonl", "w") as f:
        f.writelines(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in texts.items())
    try:                                            # same quantiles as the source task (--quantiles dataset)
        src = paths.task_dir(task)
        if (src / "meta" / "stats.json").exists():
            shutil.copy(src / "meta" / "stats.json", ds / "meta" / "stats.json")
    except FileNotFoundError:                       # tests: no source demos
        pass
    frames = int(sum(e["length"] for e in episodes))
    info = {"task": name, "source_task": task, "episodes": len(episodes), "frames": frames, "seeds": seeds,
            "raw": str(raw), "cams": {c: {"bytes": offs[c][-1]} for c in REC_CAMS}, "quality": 95,
            "code_commit": paths.code_commit()}
    (ds / "meta" / "self_collect.json").write_text(json.dumps(info, indent=1))
    (fr / "DONE").write_text(json.dumps(info, indent=1))
    return {k: info[k] for k in ("task", "episodes", "frames")}


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("collect")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--task", required=True)
    c.add_argument("--seed0", type=int, default=5000)
    c.add_argument("--episodes", type=int, default=100)
    c.add_argument("--shard", type=int, default=0)
    c.add_argument("--nshards", type=int, default=1)
    c.add_argument("--execute", type=int, default=8)
    c.add_argument("--device", default=None)
    c.add_argument("--out", required=True)
    b = sp.add_parser("build")
    b.add_argument("--raw", required=True)
    b.add_argument("--task", required=True)
    b.add_argument("--tag", required=True)
    b.add_argument("--max", type=int, default=200)
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a)
    else:
        print(json.dumps(build(Path(a.raw), a.task, a.tag, a.max)))


if __name__ == "__main__":
    main()
