"""SAM 3 text-prompted segmentation on the CPU, as a child process of policy.eval (test-time masking).

Runs in the sam3 env ($PROJ/envs/sam3; numpy < 2, torch 2.7), which cannot be imported into the dem env,
so policy/masking.py starts this file with that env's python and talks to it over stdin/stdout:

  request  (one JSON line): {"img": "<path to .npy uint8 [K, H, W, 3]>", "prompts": ["drawer", ...],
                             "min_score": 0.3, "max_masks": 8, "out": "<path to .npz>"}
  response (one JSON line): {"ok": 1, "sec": 1.23}  and the .npz holds, for image k and prompt j,
                             m_{k}_{j}: bool [n, H, W] masks (best first), s_{k}_{j}: float [n] scores

A CPU worker keeps the GPU budget free (the 8-GPU cap). Speed: see docs/research_journal.md, test 3.

    $PROJ/envs/sam3/bin/python policy/sam3_worker.py --ckpt $SCR/models/sam3/sam3.pt [--resolution 1008]
    ... --bench IMG.npy   # time one image x prompts and exit
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np
import torch


def _cpu_only():
    """sam3 0.1.0 hard-codes device='cuda' in a few image-model spots (position_encoding.py, decoder.py):
    send those to the CPU."""
    def wrap(fn):
        def f(*a, **k):
            d = k.get("device")
            if d is not None and "cuda" in str(d):
                k["device"] = "cpu"
            return fn(*a, **k)
        return f
    for name in ("zeros", "ones", "empty", "full", "arange", "tensor", "linspace", "rand", "randn", "as_tensor"):
        setattr(torch, name, wrap(getattr(torch, name)))
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.Tensor.pin_memory = lambda self, *a, **k: self      # geometry_encoders.py pins box scales


class Sam3CPU:
    def __init__(self, ckpt: str, resolution: int = 1008, threads: int = 0):
        if threads:
            torch.set_num_threads(threads)
        if not torch.cuda.is_available():
            _cpu_only()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            model = build_sam3_image_model(device="cpu", checkpoint_path=ckpt, load_from_HF=False,
                                           enable_inst_interactivity=False)
        model.eval()
        self.proc = Sam3Processor(model, resolution=resolution, device="cpu", confidence_threshold=0.0)
        self.model = model
        self._text = {}

    def segment(self, rgb, prompts, min_score: float, max_masks: int):
        # sam3's MLP (vitdet addmm_act) runs in bf16, so the CPU path needs bf16 autocast like the GPU one
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            return self._segment(rgb, prompts, min_score, max_masks)

    def _segment(self, rgb: np.ndarray, prompts: list[str], min_score: float, max_masks: int):
        from PIL import Image
        state = self.proc.set_image(Image.fromarray(np.ascontiguousarray(rgb)))
        out = []
        for p in prompts:
            if p not in self._text:
                self._text[p] = self.model.backbone.forward_text([p], device="cpu")
            state["backbone_out"].update(self._text[p])
            if "geometric_prompt" not in state:
                state["geometric_prompt"] = self.model._get_dummy_prompt()
            st = self.proc._forward_grounding(state)
            sc = st["scores"].float().cpu().numpy()
            order = np.argsort(-sc)
            order = order[sc[order] >= min_score][:max_masks]
            m = st["masks"][order, 0].cpu().numpy().astype(bool) if len(order) else np.zeros((0,) + rgb.shape[:2], bool)
            out.append((m, sc[order].astype(np.float32)))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--resolution", type=int, default=1008)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--bench", default="")
    ap.add_argument("--prompts", nargs="*", default=["drawer", "microwave", "cabinet"])
    a = ap.parse_args()
    t0 = time.time()
    eng = Sam3CPU(a.ckpt, a.resolution, a.threads)
    print(json.dumps({"ready": 1, "load_sec": round(time.time() - t0, 1), "threads": torch.get_num_threads()}),
          flush=True)
    if a.bench:
        imgs = np.load(a.bench)
        imgs = imgs[None] if imgs.ndim == 3 else imgs
        for k, im in enumerate(imgs):
            t = time.time()
            res = eng.segment(im, a.prompts, 0.0, 3)
            print(json.dumps({"img": k, "sec": round(time.time() - t, 2),
                              "best": {p: (round(float(s[0]), 3) if len(s) else None, int(m[0].sum()) if len(m) else 0)
                                       for p, (m, s) in zip(a.prompts, res)}}), flush=True)
        return
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            t = time.time()
            imgs = np.load(req["img"])
            imgs = imgs[None] if imgs.ndim == 3 else imgs
            arrs = {}
            for k, im in enumerate(imgs):
                for j, (m, s) in enumerate(eng.segment(im, req["prompts"], float(req.get("min_score", 0.3)),
                                                       int(req.get("max_masks", 8)))):
                    arrs[f"m_{k}_{j}"], arrs[f"s_{k}_{j}"] = m, s
            np.savez(req["out"], **arrs)
            print(json.dumps({"ok": 1, "sec": round(time.time() - t, 2)}), flush=True)
        except Exception as e:  # report and keep serving
            print(json.dumps({"ok": 0, "error": f"{type(e).__name__}: {e}"}), flush=True)


if __name__ == "__main__":
    main()
