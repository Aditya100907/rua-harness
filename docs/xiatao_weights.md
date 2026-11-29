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

## Conversion and checks (Sun Nov 29)

Converted with `policy.research_ckpt --lang mmbert` into `$ROOT/runs/xiatao/{hkd_left,hkd_right,btok_left}`
(job 35035300). Each round-trips through `policy.model.load_policy`. Zero-test model: `--fake`
(random init, same layout) in `runs/xiatao/untrained_left`.

**Cameras.** His runs used "agentview + wrist". RoboCasa v1.0 has `robot0_agentview_left`,
`robot0_agentview_right` and `robot0_eye_in_hand` (our left, right, wrist), so "agentview" could be
left or right. The checkpoint gives no camera names. We tested both with the open-loop check below. Left fits
clearly better on all three trained tasks, so **agentview = left**, and we score with left + wrist.

**Open-loop action error** (`policy/openloop_check.py`, 150 random training frames per task, mean
absolute error of the arm deltas over the 8 executed steps, raw units; lower is better):

| checkpoint | OpenDrawer | TurnOnMicrowave | CloseFridge | PickPlaceCounterToCabinet (not one of his 8) |
|---|---:|---:|---:|---:|
| hkd, left + wrist | **0.089** | **0.100** | **0.101** | 0.242 |
| hkd, right + wrist | 0.118 | 0.153 | 0.200 | 0.240 |
| btok, left + wrist | 0.102 | 0.106 | 0.110 | 0.266 |
| untrained | 0.542 | 0.533 | 0.579 | 0.519 |
| per-task mean action | 0.159 | 0.160 | 0.202 | 0.158 |
| repeat current action | 0.055 | 0.050 | 0.060 | 0.058 |

On his tasks the trained heads beat the mean-action baseline and the untrained model by a wide
margin. So the weights, the rebuilt normalization and the camera order work together. The untrained
model is far off, as it should be. Gripper sign agreement is 0.97 to 1.0 on trained tasks, about 0.5
untrained. "Repeat current action" is lower for every model, as in all our earlier checks (actions are
smooth over 8 steps), so it is not a bar a policy must pass here.

**Normalization.** His `norm.pt` was not shared. Stage 1 (shipped quantiles) is the same as ours by
construction. Stage 2 is rebuilt from the same 8 tasks' data. The open-loop numbers above say the
rebuild is close enough to work, but they cannot rule out a small shift.

## Scoring (submitted Sun Nov 29, `day` CPU nodes, seeds 1000+, split target)

| job | checkpoint | tasks | episodes | execute |
|---|---|---|---:|---:|
| 35035904 | untrained (zero test) | 3 smoke | 20 each | 8 |
| 35035905 | hkd left | 3 smoke | 100 each | 8 |
| 35035906 | hkd left | all 18 | 50 each | 8 |
| 35035907 | hkd left | his 8 | 50 each | 5 (his protocol) |
| 35035908 | btok left | his 8 | 50 each | 5 |
