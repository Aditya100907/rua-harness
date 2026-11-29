"""Image augmentation for training (unseen-kitchen fix (a), docs/research_journal.md Nov 29).

Applied to the camera images of a training batch on the training device, never at evaluation:
* random shift and zoom: each image is zoomed in by a factor in [1, 1 / crop] and shifted so the crop stays
  inside the frame (a random crop of crop..1 of the side, resized back to full size);
* color jitter: brightness, contrast and saturation each scaled by a factor in [1 - j, 1 + j], plus a per-channel
  gain in [1 - j/3, 1 + j/3] (white balance), clamped to [0, 1].
Each image (each camera of each sample) gets its own draw. With probability 1 - p an image is left unchanged.

Input: uint8 or float [..., H, W, 3]. Output: float32 [..., H, W, 3] in [0, 1], same shape, so it feeds
`dem.preprocess_images` unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def augment(images: torch.Tensor, p: float = 0.8, crop: float = 0.85, jitter: float = 0.3,
            generator: torch.Generator | None = None) -> torch.Tensor:
    x = images
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    else:
        x = x.float()
    lead = x.shape[:-3]
    H, W = x.shape[-3], x.shape[-2]
    x = x.reshape(-1, H, W, 3).permute(0, 3, 1, 2)            # [N, 3, H, W]
    n, dev = x.shape[0], x.device

    def u(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=generator, device="cpu").to(dev)

    on = (torch.rand(n, generator=generator).to(dev) < p).float()
    # shift and zoom: affine grid, scale s in [crop, 1] of the side, centre shift keeps the crop inside the frame
    s = 1.0 - on * (1.0 - u(crop, 1.0, n))
    tx = (1.0 - s) * u(-1.0, 1.0, n)
    ty = (1.0 - s) * u(-1.0, 1.0, n)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = s, s, tx, ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    # color jitter
    o = on[:, None, None, None]
    b = 1.0 + o * u(-jitter, jitter, n, 1, 1, 1)
    x = x * b
    c = 1.0 + o * u(-jitter, jitter, n, 1, 1, 1)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * c + m
    sat = 1.0 + o * u(-jitter, jitter, n, 1, 1, 1)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - gray) * sat + gray
    g = 1.0 + o * u(-jitter / 3, jitter / 3, n, 3, 1, 1)
    x = (x * g).clamp(0.0, 1.0)
    return x.permute(0, 2, 3, 1).reshape(*lead, H, W, 3).contiguous()
