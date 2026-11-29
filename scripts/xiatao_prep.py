"""Inspect Xiatao's shared DEM research weights and rebuild the z-score file they lack (Nov 29).

His Drive folder has a vision tower, two MeanFlow heads and a distilled mmBERT, but no norm.pt
(the stage-2 z-score of the research code). We rebuild it the way the research code did, from the
dataset's shipped per-task q01/q99 (stage 1) and the mean/std of stage-1 values over his 8 training
tasks, using every frame of the target human demos. That is a reconstruction, not his file.

    python scripts/xiatao_prep.py --dir $SCR/xiatao_weights/robocasa --out $SCR/xiatao_weights/rebuilt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

# The 8 tasks named in his READMEs (Mixer, Micro, Toast, Dish, Kettle, Drawer, Fridge, Coffee).
TASKS8 = ["OpenStandMixerHead", "TurnOnMicrowave", "CloseToasterOvenDoor", "SlideDishwasherRack",
          "TurnOnElectricKettle", "OpenDrawer", "CloseFridge", "CoffeeSetupMug"]


def inspect(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("*.pt")):
        sd = torch.load(f, map_location="cpu", weights_only=True)
        if not isinstance(sd, dict):
            out[f.name] = {"type": type(sd).__name__}
            continue
        tens = {k: v for k, v in sd.items() if torch.is_tensor(v)}
        out[f.name] = {"bytes": f.stat().st_size, "n_keys": len(sd), "n_tensors": len(tens),
                       "n_params": int(sum(v.numel() for v in tens.values())),
                       "dtypes": sorted({str(v.dtype) for v in tens.values()}),
                       "first_keys": {k: list(v.shape) for k, v in list(tens.items())[:6]},
                       "nonfinite": int(sum((~torch.isfinite(v.float())).sum() for v in tens.values()))}
        print("FILE", f.name, json.dumps(out[f.name]), flush=True)
    return out


def rebuild_norm(out: Path) -> Path:
    from policy.data import load_task_table, norm_stats_from_arrays
    per = {}
    for t in TASKS8:
        tab = load_task_table(t)
        per[t] = (tab["states"], tab["actions"])
        print("TASK", t, "frames", len(tab["states"]), "episodes", len(tab["lens"]), flush=True)
    st = norm_stats_from_arrays(per, clip=0.0, quantiles="dataset")
    z = st["zscore"]
    n = {"a_mean": torch.tensor(z["action"]["mean"], dtype=torch.float32),
         "a_std": torch.tensor(z["action"]["std"], dtype=torch.float32),
         "p_mean": torch.tensor(z["state"]["mean"], dtype=torch.float32),
         "p_std": torch.tensor(z["state"]["std"], dtype=torch.float32)}
    # constant dims (std 0) would divide by zero; the DEM Normalizer guards this, but record them
    for k in ("a_std", "p_std"):
        print("NORM", k, "zero-std dims", torch.nonzero(n[k] < 1e-8).flatten().tolist())
    out.mkdir(parents=True, exist_ok=True)
    torch.save(n, out / "norm_rebuilt.pt")
    (out / "norm_rebuilt.json").write_text(json.dumps(st, indent=1))
    return out / "norm_rebuilt.pt"


def strict_load(d: Path):
    from dem import DEM
    from policy.research_ckpt import make_config
    pol = DEM(make_config("mmbert", 2))
    for head in ("meanflow_new100m_hkd_pi05h50.pt", "meanflow_new100m_btok_g0.pt"):
        pol.load_research_checkpoints(head=str(d / head))
        print("STRICT_LOAD head OK", head, flush=True)
    pol.load_research_checkpoints(vision=str(d / "dinov3_convnext_pi05h50_g0.pt"))
    print("STRICT_LOAD vision OK", flush=True)
    # how far is the tower from the public DINOv3 ConvNeXt-B? (distilled, so it should differ)
    ref = DEM(make_config("mmbert", 2))
    a, b = pol.vision.export_weights(), ref.vision.export_weights()
    rel = [float((a[k].float() - b[k].float()).norm() / (b[k].float().norm() + 1e-12)) for k in a if a[k].numel() > 1000]
    print("VISION_VS_PUBLIC median relative diff", round(float(np.median(rel)), 4), "max", round(max(rel), 4))
    lm = torch.load(d / "mmbert_small_pi05h50_lang_v3.pt", map_location="cpu", weights_only=True)
    ref_lm = ref.language.model.state_dict()
    common = [k for k in lm if k in ref_lm and lm[k].shape == ref_lm[k].shape]
    rel = [float((lm[k].float() - ref_lm[k].float()).norm() / (ref_lm[k].float().norm() + 1e-12))
           for k in common if lm[k].numel() > 1000]
    print("LANG_VS_PUBLIC keys", len(lm), "matched", len(common), "median relative diff",
          round(float(np.median(rel)), 4) if rel else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, out = Path(a.dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = inspect(d)
    (out / "inspect.json").write_text(json.dumps(info, indent=1))
    strict_load(d)
    rebuild_norm(out)
    print("XIATAO_PREP_DONE", flush=True)


if __name__ == "__main__":
    main()
