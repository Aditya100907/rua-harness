# Xiatao's shared DEM weights (Google Drive folder)

Source: a Google Drive folder Xiatao shared in Slack on Sat Nov 28 ("the weights I had a while ago";
he expects them to match the Hugging Face release). Adi approved the download on Sun Nov 29.
Copy on Bouchet: `$SCR/xiatao_weights/robocasa/` (scratch, purged after 30 days; copy to project if kept).
Download: gdown 6.5.2 in `$SCR/tools/gdown_pkg` (pip --target, not in envs/dem), job 35034825 on `day`.
The folder is public; no login was needed. Files dated Aug 5 to Aug 8, 2026.

## Files (sizes in bytes, from `ls -l` after the download)

| file | bytes | tensors | parameters |
|---|---:|---:|---:|
| `dinov3_convnext_pi05h50_g0.pt` | 350,382,119 | 342 | 87,566,464 |
| `meanflow_new100m_hkd_pi05h50.pt` | 428,180,585 | 156 | 107,030,796 |
| `meanflow_new100m_btok_g0.pt` | 428,180,585 | 156 | 107,030,796 |
| `mmbert_small_pi05h50_lang_v3.pt` | 562,029,015 | 134 | 140,493,696 |
| `mmbert_small_pi05h50_lang_v3_proj.pt` | 19,941,883 | 4 | 4,984,832 |
| 4 README files (`*_README.md`, in Chinese) | 828 to 1,753 | | |

All tensors float32, none non-finite. SHA-256 sums are in the job log
(`logs/xiatao_dl_35034825.out` on Bouchet). Each README gives the file's byte count, and all match.

## What the files are (from the READMEs, checked by loading)

- **Vision tower** (`dinov3_convnext_pi05h50_g0.pt`): DINOv3 ConvNeXt-B, distilled from the SigLIP
  vision tower of pi0.5-RoboCasa-H50 (`DAVIAN-Robotics/pi05-robocasa-H50`) on LIBERO frames. Stage-3
  features (512-d, 16 x 16 at 256 px), ImageNet normalization. Not the public weights: the median
  relative difference per tensor from public DINOv3 ConvNeXt-B is 0.27 (max 0.50). Loads strictly into
  `DEM.vision`.
- **Two trained MeanFlow heads**, size new100m (d 768, 8 blocks, 12 heads), language width 384
  (mmBERT-small), 16-d state, 12-d action, chunk 16. Both load strictly into `DEM.head`
  (`MeanFlowTokenHead`, 107.03M parameters, the count DEM's code gives for lang_dim 384).
  Trained on cached tokens of the vision tower above (frozen), two cameras, with the **stock**
  `jhu-clsp/mmBERT-small` text encoder, on **8 RoboCasa tasks** (README names: Mixer, Micro, Toast,
  Dish, Kettle, Drawer, Fridge, Coffee; we read these as OpenStandMixerHead, TurnOnMicrowave,
  CloseToasterOvenDoor, SlideDishwasherRack, TurnOnElectricKettle, OpenDrawer, CloseFridge,
  CoffeeSetupMug). 125,820 steps, 60 epochs, batch 192, seed 42.
  - `hkd_pi05h50`: plus hidden-state distillation from the pi0.5 action expert (lambda 0.5).
    His score: 150/240 = 62.5% (30 episodes per task, replan every 5 steps, target split).
  - `btok_g0`: same recipe without distillation. His score: 134/240 = 55.8%.
- **Distilled mmBERT-small** (`mmbert_small_pi05h50_lang_v3*.pt`): mmBERT-small distilled from
  pi0.5's Gemma text tower, plus its training projection (384 to 2048). The vision README says the
  heads use stock mmBERT-small instead, so this pair is not needed to run them. Median relative
  difference from stock mmBERT-small: 0.05.
- **Normalization files: none.** The heads' README says `norm.pt` sits in the run folder on his
  machine; it was not shared. No `norm_stats.json` either.

## Classification

It holds **trained policy parts** (two trained MeanFlow heads and the distilled vision tower they were
trained with), **not** only public encoders. It is **not** the DEM paper's 18-task policy: it covers 8
of our 18 tasks, uses mmBERT-small rather than NeoBERT, and a pi0.5-distilled vision tower. It lacks the
normalization stats, so we rebuilt them (next section).

## Rebuilt normalization (our reconstruction, not his file)

`scripts/xiatao_prep.py` rebuilds the research code's two stages: stage 1 = each task's shipped
`meta/stats.json` q01/q99 (identical to recomputed ones, `docs/quantile_comparison.txt`); stage 2 =
mean and std of stage-1 values over every frame of the 8 tasks' target human demos (803,205 frames).
Saved as `$SCR/xiatao_weights/rebuilt/norm_rebuilt.pt`. If his run used a subset of demos or clipping,
the z-score differs a little; the open-loop check below tests whether it is close enough.
