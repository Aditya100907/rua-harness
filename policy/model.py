"""Command-format variants as thin wrappers around DEM. One flag switches format.

  sentence       the original instruction, color images (stock DEM)
  kv_text        rua_harness.command.to_policy_text(command), color images
  points_2d      kv_text plus grasp and place points drawn on the color images
  points_3d      kv_text plus the two 3D points as 2 extra context tokens (small MLP), point-map input
  points_3d_rgb  as points_3d but with color images (separates the effect of points and of the image input)
  pose_path      kv_text plus a short future gripper-pose path as extra tokens, point-map input
  points_3d_pmdist  points_3d's xyz point map plus grasp and place distance channels (5 channels), no point
                 tokens: the Table 2 clean control for points_3d (policy/variants.py WIDE_FORMATS)
  sentence_goal  the sentence plus one goal-pose token (base goal in the robot frame) for NavigateKitchen,
                 masked out for every other task (policy/variants.py GoalDataset)

Only `sentence` needs nothing beyond the demos. The others need hindsight labels
(policy/label_commands.py) and, for point maps, re-rendered depth.
"""
from __future__ import annotations

import torch

FORMATS = ("sentence", "kv_text", "points_2d", "points_3d", "points_3d_rgb", "pose_path", "points_3d_dist", "sentence_pm",
           "sentence_spatial", "sentence_goal", "points_3d_pmdist")


def build_policy(fmt: str = "sentence", cams: int = 2, offline: bool = False, freeze_vision: bool = False,
                 dispersive_weight: float = 0.25, ratio_r_eq_t: float = 0.5, head_size: str = "new100m"):
    from dem import DEM, DEMConfig
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {FORMATS}")
    cfg = DEMConfig(action_dim=12, proprio_dim=16, chunk=16, num_cameras=cams, freeze_vision=freeze_vision,
                    vision_pretrained=not offline, language_pretrained=not offline,
                    dispersive_weight=dispersive_weight, ratio_r_eq_t=ratio_r_eq_t, head_size=head_size)
    if fmt in ("sentence", "kv_text", "points_2d", "points_3d_dist", "sentence_spatial", "sentence_pm"):
        return DEM(cfg)
    from policy.variants import PointDEM
    return PointDEM(cfg, fmt)


def load_policy(path, offline: bool = False, map_location="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    fmt = ck.get("rua_format", "sentence")
    if fmt == "diffusion_policy":        # end-to-end baseline (policy/diffusion_policy.py)
        from policy.diffusion_policy import DPPolicy
        return DPPolicy.load(path, map_location=map_location)
    if fmt in ("sentence", "kv_text", "points_2d", "points_3d_dist", "sentence_spatial", "sentence_pm"):  # plain DEM
        from dem import DEM
        return DEM.load(path, map_location=map_location)
    from policy.variants import PointDEM
    return PointDEM.load(path, map_location=map_location)


def wrap_dataset(ds, args):
    if args.format == "sentence" and not getattr(args, "text_aug", 0.0):
        return ds
    if args.format == "sentence_goal":
        from policy.variants import GoalDataset
        return GoalDataset(ds, point_noise_cm=args.point_noise_cm)
    from policy.variants import CommandDataset
    return CommandDataset(ds, args.format, labels_dir=args.labels_dir, point_noise_cm=args.point_noise_cm,
                          name_dropout=getattr(args, "name_dropout", 0.0),
                          mark_radius=getattr(args, "mark_radius", 4), mark_all_cams=getattr(args, "mark_all_cams", False),
                          noise_per_episode=getattr(args, "noise_per_episode", False),
                          text_aug=getattr(args, "text_aug", 0.0), name_noise=getattr(args, "name_noise", 0.0),
                          primitives_dir=getattr(args, "primitives_dir", None))


class DoneHead(torch.nn.Module):
    """Learned "done" output (Part L backlog): predicts episode progress in [0, 1] from the mean vision
    token and the stage-1 state. Kept outside the DEM module (saved as ckpt_*.done.pt) so DEM checkpoints
    stay loadable by DEM.load. run_skill can stop when progress stays above a threshold."""

    def __init__(self, vis_dim: int = 512, proprio_dim: int = 16, hidden: int = 256):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(vis_dim + proprio_dim, hidden), torch.nn.GELU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))

    def forward(self, vis_tokens, proprio):
        return torch.sigmoid(self.net(torch.cat([vis_tokens.float().mean(1), proprio.float()], -1))).squeeze(-1)


def mse_loss(policy, vis, batch, dev, extra):
    """Objective "mse": deterministic regression through the same head. The head sees z = 0, r = 0, t = 1,
    and the action is x = z - u = -u, which is exactly what `act(..., z0=zeros, nfe=1)` returns."""
    x = policy.action_norm.normalize(batch["actions"].to(dev).float())
    if extra and hasattr(policy, "_cond"):
        cond = policy._cond(vis, batch["state"], batch["text"], None, extra.get("points"), extra.get("path"))
    else:
        lt, lm = policy._language_for(batch["text"], None, vis.shape[0])
        cond = policy.build_cond(vis, lt, lm, batch["state"])
    B = x.shape[0]
    z = torch.zeros_like(x).to(policy.compute_dtype)
    u = policy.head(z, torch.zeros(B, device=x.device), torch.ones(B, device=x.device), cond)
    sq = (-u.float() - x).pow(2).mean()
    return sq, {"raw_mse": float(sq.detach())}


def forward_loss(policy, batch: dict, dev: str, use_bf16: bool, done_head=None, done_weight: float = 0.1,
                 objective: str = "meanflow"):
    from policy.variants import prep_images      # dem.preprocess_images, plus 5-channel points_3d_pmdist frames
    images = prep_images(batch["images"].to(dev, non_blocking=True), size=256)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        vis = policy.encode_vision(images)
    extra = {k: batch[k].to(dev) for k in ("points", "path") if k in batch}
    if objective == "mse":
        loss, aux = mse_loss(policy, vis.float(), batch, dev, extra)
    else:
        loss, aux = policy.loss(None, batch["state"], batch["actions"], texts=batch["text"], vis_tokens=vis.float(),
                                **extra)
    if done_head is not None:
        pred = done_head(vis, batch["state"].to(dev))
        dl = torch.nn.functional.mse_loss(pred, batch["progress"].to(dev).float())
        loss = loss + done_weight * dl
        aux = dict(aux, done_mse=float(dl.detach()))
    return loss, aux


def shifted_sample_rt(self, B: int, device, alpha: float = 4.0):
    """Noise-shifted (r, t) sampler, litreview file 47, Sec. 4 item 2 (and item 9: the same sampler for r and t).

    Our convention z = (1 - t) x + t eps, so t = 1 is pure noise (where one-step inference queries).
    u ~ U(0, 1), s = u / (1 + (alpha - 1)(1 - u)), t = 1 - s. alpha = 4: P(t > 0.9) = 31%, median t = 0.80.
    r != t rows: two draws, t = max, r = min (as DEM's logit-normal sampler). r = t rows: t is ONE fresh draw,
    not the max of two (file 47 item 2, "draw t once, unbiased"). The r = t share stays self.ratio."""
    def draw(n):
        u = torch.rand(n, device=device)
        return 1 - u / (1 + (alpha - 1) * (1 - u))
    a, b = draw(B), draw(B)
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    eq = torch.rand(B, device=device) < self.ratio
    t1 = draw(B)
    return torch.where(eq, t1, r), torch.where(eq, t1, t)


def set_time_sampler(policy, name: str = "logitnormal"):
    """Swap the MeanFlow objective's (r, t) sampler in place. 'logitnormal' keeps DEM's own."""
    import types
    obj = getattr(policy, "objective", None)
    if obj is None or name == "logitnormal":
        return policy
    if name == "shift4":
        obj.sample_rt = types.MethodType(shifted_sample_rt, obj)
        return policy
    raise ValueError(f"unknown time sampler {name!r}")
