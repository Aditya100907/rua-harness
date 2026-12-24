"""Train DEM on RoboCasa demos.

Recipe from the DEM README / examples/train_minimal.py: AdamW (head 1e-4, vision
5e-5, weight decay 1e-4, betas 0.9/0.95), cosine schedule, gradient clip 1.0,
frozen NeoBERT with cached tokens, fine-tuned DINOv3 ConvNeXt-B under bf16
autocast (CUDA only), head and loss in fp32.

Output folder:
  config.json         every argument, the code commit, the dataset size
  norm_stats.json     per-task quantiles + global z-score (see policy/data.py)
  ckpt_0005000.pt     DEM.save() files (head + vision; frozen NeoBERT is re-downloaded on load)
  train_state.pt      optimizer, scheduler, step, RNG, path of the matching ckpt (for --resume)
  train_log.csv       step, loss, raw_mse, lr_head, steps_per_sec, data_frac, gpu_mem_gb

    python -m policy.train --tasks OpenDrawer --steps 50 --batch 4 --device mps --out ~/apollo-lab/runs/train_test
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from policy import paths

_SIGNALLED = []   # set by SIGTERM (scavenge preemption, scancel, requeue): save at the next step and exit


def _on_sigterm(signum, frame):
    _SIGNALLED.append(signum)
from policy.variants import collate_variant
from policy.data import RoboCasaDataset, collate, load_norm_stats, save_norm_stats, zscore_normalizers


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=paths.SMOKE_TASKS)
    ap.add_argument("--all-tasks", action="store_true", help="the 18 atomic-seen tasks")
    ap.add_argument("--cams", nargs="+", default=["left", "right"])
    ap.add_argument("--format", default="sentence", help="command format (policy/model.py)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--stop-at", type=int, default=0,
                    help="end at this step with the --steps schedule unchanged (schedule L: 300k cosine stopped at 150k)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-vision", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", "--warmup-steps", dest="warmup", type=int, default=0,
                    help="linear warmup over the first N optimizer steps")
    ap.add_argument("--lr-schedule", default="cosine", choices=["cosine", "constant"],
                    help="after warmup: cosine decay to 0 at --steps (DEM README), or hold each group at its "
                         "base lr (--lr-head, --lr-vision); Xiatao, Nov 28: warmup 2000, end lr 1e-4")
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="micro-batches per optimizer step (global batch = batch x accum x GPUs); "
                         "same gradient as DDP over that many GPUs")
    ap.add_argument("--time-sampler", default="logitnormal", choices=["logitnormal", "shift4"],
                    help="MeanFlow / FM (r, t) sampler: DEM's logit-normal(-0.4, 1), or the noise-shifted alpha = 4 "
                         "sampler (litreview 47, Sec. 4 items 2 and 9; policy/model.py shifted_sample_rt)")
    ap.add_argument("--freeze-vision", action="store_true")
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/train_state.pt if it exists")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--offline", action="store_true", help="random-init towers, no Hub downloads (tests)")
    ap.add_argument("--max-hours", type=float, default=0, help="save and exit after this long (0 = no limit)")
    ap.add_argument("--episodes-json", default=None, help="task -> training episode ids (held-out splits)")
    ap.add_argument("--point-noise-cm", type=float, default=2.0, help="training noise on command points")
    ap.add_argument("--labels-dir", default=None, help="hindsight command labels (policy/label_commands.py)")
    ap.add_argument("--video", action="store_true", help="decode mp4 directly (slow, no frame store needed)")
    ap.add_argument("--done-head", action="store_true", help="also train a progress / done output (DoneHead)")
    ap.add_argument("--head-size", default="new100m", choices=["small", "new100m", "large"],
                    help="action head size (DEM MeanFlowTokenHead.SIZES; research D49 capacity bracket)")
    ap.add_argument("--dispersive-weight", type=float, default=0.25, help="DEM recipe: 0.25")
    ap.add_argument("--objective", default="meanflow", choices=["meanflow", "fm", "mse"],
                    help="meanflow (DEM recipe); fm = plain flow matching (r = t, sample with --nfe > 1); "
                         "mse = deterministic regression (evaluate with --z0 zero)")
    ap.add_argument("--name-dropout", type=float, default=0.0,
                    help="probability of replacing the object name with 'object' in the command text (point formats)")
    ap.add_argument("--name-noise", type=float, default=0.0,
                    help="P-5: share of pick-like training episodes whose command names another object in the scene "
                         "(point kept on the true target; fixed per episode; never at test)")
    ap.add_argument("--text-aug", type=float, default=0.0,
                    help="probability the command text is a paraphrase (policy/paraphrase.py; agent-wording fix)")
    ap.add_argument("--mark-radius", type=int, default=4, help="points_2d mark radius in px (P-2: about 11)")
    ap.add_argument("--mark-all-cams", action="store_true",
                    help="points_2d: draw on every camera incl. the wrist (needs 3-camera depth renders, --depth-dir)")
    ap.add_argument("--noise-per-episode", action="store_true", help="hold the point noise fixed for each episode")
    ap.add_argument("--depth-noise", default="", help="depth-noise level for point-map formats (policy/noise SWEEP)")
    ap.add_argument("--depth-dir", default=None, help="re-rendered depth folder for point-map formats (sets RUA_DEPTH)")
    ap.add_argument("--norm-stats-from", default=None,
                    help="use this norm_stats.json instead of computing it (R1: the k50 run reuses the k=0 run's "
                         "stats so the added samples are the only change); ignored on resume")
    ap.add_argument("--init-from", default=None,
                    help="start from this checkpoint (e.g. a converted research checkpoint, policy/research_ckpt.py); "
                         "its folder's norm_stats.json is used, not recomputed")
    ap.add_argument("--init-new-task-stats", action="store_true",
                    help="with --init-from: --tasks missing from the init's norm_stats.json get their own q01/q99 "
                         "(recomputed over their frames; the init's z-score stage is kept) instead of an error. "
                         "R6 real-arm fine-tuning (research 430). Off: unchanged")
    ap.add_argument("--quantiles", default="recompute", choices=["recompute", "dataset"],
                    help="stage-1 q01/q99: recompute over training frames, or the dataset's shipped meta/stats.json")
    ap.add_argument("--composite-tasks", nargs="*", default=[],
                    help="also train on these composite tasks' demos, split into subtask segments, each with its "
                         "subtask instruction (policy/data.py load_composite_table)")
    ap.add_argument("--composite-holdout", type=int, default=20,
                    help="composite episodes 0..N-1 are left out (the composite evaluation scenes)")
    ap.add_argument("--composite-seg-stats", action="store_true",
                    help="normalize composite segments with per-subtask-type stage-1 statistics computed from the "
                         "composite segments (norm_stats.json segment_stats) instead of their mapped atomic task's; "
                         "composite evaluation then uses the same statistics (policy/eval.py PolicyRunner)")
    ap.add_argument("--composite-frac", type=float, default=0.0,
                    help="fraction of samples drawn from composite segments (0 = uniform over all frames)")
    ap.add_argument("--state-noise-cm", type=float, default=0.0,
                    help="hand-off augmentation: Gaussian noise (std, cm) on the gripper position in the state input "
                         "(base frame), images and actions unchanged (policy/handoff.py)")
    ap.add_argument("--state-noise-frac", type=float, default=0.5, help="share of samples that get --state-noise-cm")
    ap.add_argument("--self-tasks", nargs="*", default=[],
                    help="also train on these self-collected tasks (<Task>__self_<tag>, policy/self_collect.py), "
                         "normalized with their source task's statistics; needs --init-from. They are left out of "
                         "config 'tasks', so the watcher scores only the real tasks")
    ap.add_argument("--self-frac", type=float, default=0.0,
                    help="fraction of samples drawn from --self-tasks frames (0 = uniform over all frames); "
                         "single-GPU only, not with --composite-frac")
    ap.add_argument("--pre-tasks", nargs="*", default=[],
                    help="unseen-kitchen fix (b): also train on these pretrain-split human demos (<Task>__pre, "
                         "policy/paths.py), with the source task's statistics; left out of config 'tasks', so the "
                         "watcher scores only the real tasks. Episode subsets via --episodes-json")
    ap.add_argument("--mg-tasks", nargs="*", default=[],
                    help="varied starts (docs/varied_starts.md): also train on RoboCasa's MimicGen demos of these tasks "
                         "(<Task>__mg, pretrain split, policy/paths.py), the first --mg-episodes of each, with the "
                         "source task's statistics; left out of config 'tasks', so the watcher scores only the real tasks")
    ap.add_argument("--mg-episodes", type=int, default=500, help="MimicGen demos per task (the first N)")
    ap.add_argument("--mg-episodes-task", default="",
                    help="per-task override of --mg-episodes, '<Task>__mg=2000,...' (research D3 pick-place top-up); "
                         "the frames of an override task must be extracted for that count (own --frames-base)")
    ap.add_argument("--frames-base", default=None,
                    help="frame store root (sets RUA_FRAMES; kept in args.txt so a resubmitted run reads the same "
                         "frames). Default $SCR/frames")
    ap.add_argument("--img-aug", type=float, default=0.0,
                    help="unseen-kitchen fix (a): probability per image of random shift/zoom (crop 0.85..1) and color "
                         "jitter (+-30%% brightness, contrast, saturation; policy/img_aug.py). RGB formats only")
    ap.add_argument("--mask-dir", default=None,
                    help="test 3: training keep-masks from policy/mask_render.py (simulator segmentation, training "
                         "kitchens); a frame of a rendered demo is masked (gray outside robot + target) with --mask-frac")
    ap.add_argument("--primitives-dir", default=None,
                    help="primitives track (policy/primitives.py): segment label dir; each frame's command is its "
                         "segment's primitive name + target/goal points. Default off")
    ap.add_argument("--prim-holdout", type=int, default=50, help="with --primitives-dir: last N demos per task left out")
    ap.add_argument("--mask-frac", type=float, default=1.0, help="probability a frame of a rendered demo is masked")
    ap.add_argument("--clip-norm", type=float, default=0.0, help="clip stage-1 normalized state/actions to +-this (0 = off)")
    a = ap.parse_args(argv)
    if a.all_tasks:
        a.tasks = list(paths.ATOMIC_SEEN)
    if a.img_aug > 0 and a.format not in ("sentence", "kv_text", "points_2d"):
        ap.error("--img-aug needs color images (sentence, kv_text, points_2d)")
    return a


def lr_lambda(step: int, total: int, warmup: int, schedule: str = "cosine") -> float:
    if warmup and step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def build(args, ds_stats: dict, device: str):
    from policy.model import build_policy
    policy = build_policy(args.format, cams=len(args.cams), offline=args.offline,
                          freeze_vision=args.freeze_vision,
                          dispersive_weight=getattr(args, "dispersive_weight", 0.25),
                          ratio_r_eq_t=1.0 if getattr(args, "objective", "meanflow") == "fm" else 0.5,
                          head_size=getattr(args, "head_size", "new100m"))
    a_norm, p_norm = zscore_normalizers(ds_stats)
    policy.action_norm, policy.proprio_norm = a_norm, p_norm
    return policy.to(device)


def code_hash() -> dict:
    """Content hash of the code a run trains with (research D39, Dec 1: git tags on the cluster name the checkout, not
    the rsynced code). sha256 over policy/*.py and the DEM package's .py files, plus a per-file map."""
    import hashlib
    files = sorted(Path(__file__).resolve().parent.glob("*.py"))
    try:
        import dem
        files += sorted(Path(dem.__file__).resolve().parent.rglob("*.py"))
    except Exception:
        pass
    h, per = hashlib.sha256(), {}
    for f in files:
        b = f.read_bytes()
        h.update(f.name.encode()); h.update(b)
        per[f.name] = hashlib.sha256(b).hexdigest()[:12]
    return {"all": h.hexdigest()[:16], "files": per}


def init_from(args, dev: str):
    """Start from a checkpoint (DEM file). Sentence-style formats load it as is; point formats copy its
    weights into a PointDEM and start the point encoder fresh. Normalizers come from the checkpoint."""
    from policy.model import load_policy
    base = load_policy(args.init_from)
    if args.format in ("sentence", "kv_text", "points_2d", "sentence_pm", "points_3d_dist"):   # plain DEM (model.load_policy)
        return base.to(dev)
    from policy.variants import PointDEM
    pol = PointDEM(base.config, args.format)
    missing, unexpected = pol.load_state_dict(base.state_dict(), strict=False)
    bad = [k for k in missing if not k.startswith("geo.")]
    if bad or unexpected:
        raise RuntimeError(f"init-from mismatch: missing {bad[:5]}, unexpected {unexpected[:5]}")
    pol.action_norm, pol.proprio_norm = base.action_norm, base.proprio_norm
    return pol.to(dev)


def save_ckpt(policy, out: Path, step: int, fmt: str = "sentence") -> Path:
    p = out / f"ckpt_{step:07d}.pt"
    tmp = p.with_suffix(".tmp")
    policy.save(tmp)
    ck = torch.load(tmp, map_location="cpu", weights_only=True)
    ck.setdefault("rua_format", fmt)          # every checkpoint names its command format
    torch.save(ck, tmp)
    os.replace(tmp, p)
    return p


def add_new_task_stats(stats: dict, tasks: list[str], episodes: dict | None, quantiles: str = "recompute") -> dict:
    """--init-new-task-stats (R6, research 430): tasks the init checkpoint never saw (e.g. real-arm tasks) get their
    own stage-1 q01/q99 over their training frames; the init's z-score stage is kept, so the checkpoint's
    normalizers stay as trained. Constant (padded) dims stay constant (Quantile.valid: unit range) and decode back exactly."""
    from policy.data import load_task_table, norm_stats_from_arrays
    for t in tasks:
        tb = load_task_table(t)
        keep = (episodes or {}).get(t)
        s, a = tb["states"], tb["actions"]
        if keep is not None:
            rows = np.concatenate([np.arange(tb["starts"][e], tb["starts"][e] + tb["lens"][e]) for e in keep])
            s, a = s[rows], a[rows]
        stats["per_task"][t] = norm_stats_from_arrays({t: (s, a)}, stats.get("clip", 0.0), quantiles)["per_task"][t]
        print(f"init-new-task-stats: {t} q01/q99 from its {len(a)} frames (z-score from --init-from)", flush=True)
    return stats


def main(argv=None) -> None:
    import sys
    av = list(sys.argv[1:] if argv is None else argv)
    if "diffusion_policy" in av:      # the Diffusion Policy baseline has its own loop (policy/dp_train.py)
        from policy import dp_train
        return dp_train.main(av)
    args = parse_args(argv)
    if args.depth_dir:
        os.environ["RUA_DEPTH"] = args.depth_dir      # read by policy.rerender.PointMapStore (inherited by workers)
    if args.depth_noise:
        os.environ["RUA_DEPTH_NOISE"] = args.depth_noise
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device
    # Multi-GPU (torchrun): each rank computes gradients on its own batch; gradients are averaged with
    # all_reduce before every step (what DDP does). Done by hand because MeanFlow's loss differentiates
    # the head with torch.func.jvp, which does not go through a DDP wrapper's forward.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = 0
    if world > 1:
        import torch.distributed as dist
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        dev = f"cuda:{local}"
    is_main = rank == 0

    import signal
    signal.signal(signal.SIGTERM, _on_sigterm)   # before the DataLoader forks: workers inherit it and keep going
    state_path = out / "train_state.pt"
    resuming = args.resume and state_path.exists()
    stats = load_norm_stats(out / "norm_stats.json") if resuming else None
    if args.norm_stats_from and not resuming:
        if args.init_from:
            raise ValueError("--norm-stats-from and --init-from both set the statistics: pick one")
        stats = load_norm_stats(Path(args.norm_stats_from))
        missing = [t for t in args.tasks if t not in stats["per_task"]]
        if missing:
            raise ValueError(f"--norm-stats-from stats lack tasks {missing}")
        print(f"norm stats from {args.norm_stats_from}", flush=True)
    if args.init_from and not resuming:
        stats = load_norm_stats(Path(args.init_from).parent / "norm_stats.json")
        missing = [t for t in args.tasks + [paths.source_task(t) for t in list(args.self_tasks) + list(args.mg_tasks)]
                   if t not in stats["per_task"]]
        new_tasks = [t for t in missing if t in args.tasks] if args.init_new_task_stats else []
        if [t for t in missing if t not in new_tasks]:
            raise ValueError(f"--init-from stats lack tasks {[t for t in missing if t not in new_tasks]}")
    else:
        new_tasks = []
    os.environ["RUA_MG_EPISODES"] = str(args.mg_episodes)   # read by policy.data (inherited by workers)
    os.environ["RUA_MG_EPISODES_TASK"] = args.mg_episodes_task
    if args.frames_base:
        os.environ["RUA_FRAMES"] = args.frames_base
    if args.init_from and not resuming:
        for t in args.mg_tasks:            # MimicGen demos share the source task's stage-1 quantiles
            stats["per_task"][t] = stats["per_task"][paths.source_task(t)]
    if args.self_tasks:
        if not args.init_from:
            raise ValueError("--self-tasks needs --init-from (statistics must not be recomputed over own rollouts)")
        for t in args.self_tasks:      # own rollouts share the source task's stage-1 quantiles
            stats["per_task"][t] = stats["per_task"][paths.source_task(t)]
    episodes = json.loads(Path(args.episodes_json).read_text()) if args.episodes_json else None
    if args.primitives_dir:          # primitives track: segmented demos only, last --prim-holdout demos left out
        from policy.primitives import train_episodes
        pe = train_episodes(args.tasks, Path(args.primitives_dir), args.prim_holdout)
        episodes = {t: [e for e in pe[t] if episodes is None or e in set(episodes.get(t, pe[t]))]
                    for t in args.tasks} | {k: v for k, v in (episodes or {}).items() if k not in pe}
    if new_tasks:
        add_new_task_stats(stats, new_tasks, episodes, args.quantiles)
    from policy.model import wrap_dataset
    ds = RoboCasaDataset(args.tasks + list(args.self_tasks) + list(args.pre_tasks) + list(args.mg_tasks), cams=tuple(args.cams), norm_stats=stats, episodes=episodes,
                         use_video=args.video, clip=args.clip_norm, quantiles=args.quantiles,
                         composite=args.composite_tasks, composite_holdout=args.composite_holdout,
                         segment_stats=args.composite_seg_stats)
    if args.mask_dir:
        from policy.mask_render import MaskStore
        ds.mask_store, ds.mask_frac = MaskStore(Path(args.mask_dir)), args.mask_frac
        have = {t: len(list((Path(args.mask_dir) / t).glob("episode_*.npz"))) for t in args.tasks}
        print("training masks per task:", have, flush=True)
        if min(have.values()) < 20:          # masks not rendered yet: refuse to train an unmasked "masked" run
            raise SystemExit(f"--mask-dir {args.mask_dir}: too few masked demos {have}")
    ds = wrap_dataset(ds, args)
    stats = ds.norm_stats
    if not resuming and is_main:
        save_norm_stats(stats, out / "norm_stats.json")
    cfg = dict(vars(args), code_commit=paths.code_commit(), code_hash=code_hash(), n_samples=len(ds), world_size=world,
               global_batch=args.batch * world * args.grad_accum,
               noise_rng="variants.sample_rng: loader seed (--seed) + worker seed + sample index + visit (Dec 21)",
               n_episodes=int(sum(len(t["lens"]) for t in ds.tables if not t.get("composite"))),
               n_mg_frames=int(sum(int(np.sum(t["lens"])) for t in ds.tables if paths.is_mg_task(t["task"]))),
               n_self_frames=int(sum(int(np.sum(t["lens"])) for t in ds.tables if paths.is_self_task(t["task"]))),
               n_composite_segments=int(sum(len(t["lens"]) for t in ds.tables if t.get("composite"))), instructions=len(ds.instructions()))
    if is_main:
        (out / ("config_resume.json" if resuming else "config.json")).write_text(json.dumps(cfg, indent=1))

    if resuming:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        from policy.model import load_policy
        policy = load_policy(st["ckpt"], offline=args.offline).to(dev)
        step = int(st["step"])
    else:
        if args.init_from:
            policy = init_from(args, dev)
            # the loaded config carries DEM's defaults; honor the command line (Nov 29, Xiatao-weights test)
            policy.objective.disp_w = policy.config.dispersive_weight = args.dispersive_weight
            if args.freeze_vision:
                policy.config.freeze_vision = True
                for p_ in policy.vision.parameters():
                    p_.requires_grad_(False)
        else:
            policy = build(args, stats, dev)     # same seed on every rank, so the weights start identical
        step = 0
    policy.train()
    from policy.model import set_time_sampler
    set_time_sampler(policy, getattr(args, "time_sampler", "logitnormal"))   # not saved in the ckpt: reapplied on resume
    if world > 1:
        torch.manual_seed(args.seed * 1000 + rank)   # different MeanFlow noise per rank

    # Language tokens once per distinct instruction (frozen NeoBERT caches them inside DEM).
    if policy.language.tokenizer is None:               # offline test mode: fixed random ids per string
        g = torch.Generator().manual_seed(0)
        for text in ds.instructions():
            ids = torch.randint(1, 100, (1, 8), generator=g).to(dev)
            tok, mask = policy.language.encode_ids(ids, torch.ones_like(ids))
            policy.cache_instruction(text, tok[0], mask[0])
    else:
        with torch.no_grad():
            texts = ds.instructions()
            for k in range(0, len(texts), 512):      # chunks: paraphrase sets reach thousands of strings
                policy.encode_language(texts[k:k + 512])

    done_head = None
    groups = policy.parameter_groups(args.lr_head, args.lr_vision)
    if getattr(args, "done_head", False):
        from policy.model import DoneHead
        done_head = DoneHead(policy.vision.embed_dim, 16).to(dev)
        if resuming and Path(str(st["ckpt"]).replace(".pt", ".done.pt")).exists():
            done_head.load_state_dict(torch.load(str(st["ckpt"]).replace(".pt", ".done.pt"), map_location=dev))
        groups.append({"params": list(done_head.parameters()), "lr": args.lr_head})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.steps, args.warmup, args.lr_schedule))
    if resuming:
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["torch_rng"])
        if st.get("np_rng") is not None:
            np.random.set_state(st["np_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"resumed from {st['ckpt']} at step {step}", flush=True)
    trainable = [p for g_ in opt.param_groups for p in g_["params"]]

    gen = torch.Generator().manual_seed(args.seed + step)
    sampler = None
    if args.composite_frac and args.composite_tasks:
        if world > 1:
            raise ValueError("--composite-frac is single-GPU only")
        w_ = torch.as_tensor(ds.sample_weights(args.composite_frac), dtype=torch.double)
        sampler = torch.utils.data.WeightedRandomSampler(w_, num_samples=len(ds), replacement=True, generator=gen)
    elif args.self_frac and args.self_tasks:
        if world > 1:
            raise ValueError("--self-frac is single-GPU only")
        w_ = torch.as_tensor(ds.self_weights(args.self_frac), dtype=torch.double)
        sampler = torch.utils.data.WeightedRandomSampler(w_, num_samples=len(ds), replacement=True, generator=gen)
    elif world > 1:
        sampler = torch.utils.data.distributed.DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True,
                                                                  seed=args.seed + step, drop_last=True)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch, shuffle=sampler is None, sampler=sampler, drop_last=True,
        num_workers=args.workers,
        collate_fn=collate if args.format == "sentence" else collate_variant, generator=gen, persistent_workers=args.workers > 0,
        pin_memory=dev.startswith("cuda"), prefetch_factor=4 if args.workers > 0 else None)
    use_bf16 = dev.startswith("cuda")
    from policy.model import forward_loss
    eef_scale = None
    if args.state_noise_cm > 0:       # metres per stage-1 unit of the gripper position, per training task
        base_ds = getattr(ds, "base", ds)
        eef_scale = torch.as_tensor(np.stack([q[0].scale[7:10] if q is not None else np.ones(3)
                                              for q in base_ds.quant]), dtype=torch.float32)

    log_f = open(out / ("train_log.csv" if is_main else f"train_log_rank{rank}.csv"), "a", newline="")
    log = csv.writer(log_f)
    if log_f.tell() == 0:
        log.writerow(["step", "loss", "raw_mse", "lr_head", "steps_per_sec", "data_frac", "gpu_mem_gb", "wall"])
    t_start = time.time()
    t_win, data_t, n_win = time.time(), 0.0, 0
    losses, mses = [], []
    done = False
    epoch = 0
    micro = 0
    while not done:
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        epoch += 1
        t_d = time.time()
        for batch in dl:
            data_t += time.time() - t_d
            if eef_scale is not None:
                st_ = batch["state"]
                on = (torch.rand(st_.shape[0]) < args.state_noise_frac).float()[:, None]
                nz = torch.randn(st_.shape[0], 3) * (args.state_noise_cm / 100.0) / eef_scale[batch["task"]]
                st_ = st_.clone()
                st_[:, 7:10] += on * nz
                batch["state"] = st_
            if args.img_aug > 0:
                from policy.img_aug import augment
                batch["images"] = augment(batch["images"].to(dev, non_blocking=True), p=args.img_aug)
            loss, aux = forward_loss(policy, batch, dev, use_bf16, done_head=done_head, objective=args.objective)
            if micro == 0:
                opt.zero_grad(set_to_none=True)
            (loss / args.grad_accum).backward()
            micro += 1
            losses.append(loss.item())
            mses.append(float(aux.get("raw_mse", float("nan"))))
            if micro < args.grad_accum:          # accumulate the next micro-batch first
                t_d = time.time()
                continue
            micro = 0
            if world > 1:
                for p_ in trainable:
                    if p_.grad is None:
                        p_.grad = torch.zeros_like(p_)
                    dist.all_reduce(p_.grad, op=dist.ReduceOp.SUM)
                    p_.grad.div_(world)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            step += 1
            n_win += 1
            if step % args.log_every == 0 or step == args.steps:
                el = time.time() - t_win
                mem = torch.cuda.max_memory_allocated() / 1e9 if dev.startswith("cuda") else 0
                row = [step, np.mean(losses), np.mean(mses), opt.param_groups[0]["lr"], n_win / el,
                       data_t / el, round(mem, 2), round(time.time() - t_start, 1)]
                log.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])
                log_f.flush()
                print(f"step {step} loss {row[1]:.4f} mse {row[2]:.4f} lr {row[3]:.2e} "
                      f"{row[4]:.2f} it/s data {row[5]:.0%} mem {mem:.1f}G", flush=True)
                t_win, data_t, n_win, losses, mses = time.time(), 0.0, 0, [], []
            out_of_time = bool(args.max_hours and (time.time() - t_start) > args.max_hours * 3600) or bool(_SIGNALLED)
            if world > 1:          # every rank stops at the same step
                flag = torch.tensor([float(out_of_time)], device=dev)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                out_of_time = bool(flag.item())
            at_stop = bool(args.stop_at and step >= args.stop_at)
            if (step % args.save_every == 0 or step >= args.steps or out_of_time or at_stop) and is_main:
                ck = save_ckpt(policy, out, step, args.format)
                if done_head is not None:
                    torch.save(done_head.state_dict(), str(ck).replace(".pt", ".done.pt"))
                torch.save({"step": step, "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                            "ckpt": str(ck)}, state_path.with_suffix(".tmp"))
                os.replace(state_path.with_suffix(".tmp"), state_path)
                print(f"saved {ck}", flush=True)
            if step >= args.steps or out_of_time or at_stop:
                done = True
                break
            t_d = time.time()
    log_f.close()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        why = "signal" if _SIGNALLED else "time limit"
        print("TRAIN DONE" if step >= args.steps or (args.stop_at and step >= args.stop_at)
              else f"TRAIN STOPPED at {step} ({why})", flush=True)


if __name__ == "__main__":
    main()
