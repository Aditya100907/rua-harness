# Why DEM's MeanFlow head did not train here, and what made it train (finding, Nov 29)

Sources: `docs/research_journal.md` (entries Nov 27 and Nov 29), `docs/xiatao_weights.md`,
`docs/decisions_log.md`, literature review file 47 (Adi's Mac, not in this repo).

**Terms.** *MeanFlow*: DEM's one-step generative action head and its loss. *R0*: our earlier failed
batch-256 MeanFlow run (mf_ddp4_bs256). *Open-loop MAE*: mean absolute error of the arm actions over the 8
executed steps on 150 OpenDrawer training frames, raw units; always predicting the task's mean action
scores 0.159. *One-step error*: squared error of the one-step sample against the demo action in normalized
space, on 256 frames of OpenDrawer and TurnOnMicrowave, same frames and noise for every model; predicting
the mean scores 0.627 in our runs' normalization and 0.657 in Xiatao's. Success counts are simulator
episodes, seeds from 1000, one step of MeanFlow with random noise; brackets are Wilson 95% intervals.
Every run here is one training seed.

## Summary

MeanFlow did not fail because of our loss, sampler code, inference or evaluation. It failed because of the
**learning-rate schedule** we copied from the DEM README: cosine decay to zero over short runs. With
Xiatao's recipe (batch 256, 2000-step warmup, learning rate held at 1e-4 after warmup) the same model,
data and code reach **78/300 = 26.0% [21.4, 31.2]** on the 3 smoke tasks at 20k steps (OpenDrawer 41/100,
TurnOnMicrowave 32/100, PickPlace 5/100), against 4/300 for R0 and 0/50 drawer for run1. Two other findings:
**fine-tuning the vision tower pulls a trained MeanFlow head off its optimum** (600 steps cost Xiatao's
head about 6 points; freezing the tower costs nothing), and **the noise-shifted time sampler from file 47
learns fastest early but diverges** at constant lr 1e-4. One caveat limits the schedule claim: no
batch-256 cosine run went to 20k (controls were queued and then stopped, see section 6).

## 1. What failed

- run1 (batch 64, cosine, 20k): 0/50 on drawer and pick-place at 5k and 10k. run2 (18 tasks, batch 64):
  0/24 on each smoke task at 70k. f4_kv_text 20k: 7/100 microwave, 0/100 on the other two.
- R0 (batch 256 = 4 GPUs x 64, 5k, no warmup, cosine to 0, cameras left + right): PickPlace 0/100,
  OpenDrawer 3/100, Microwave 1/100; pooled 4/300 = 1.3% [0.5, 3.4]. Open-loop MAE 0.204, worse than the
  mean action. One-step error 1.023, worse than predicting the mean (0.627). Output spread across noise
  draws 0.183 vs across frames 0.094: the noise drives the action more than the inputs do.
- One-demo overfit (overfit1_paper, 2k steps, batch 64): open-loop MAE 0.095 on that demo, against 0.009
  for regression.
- Plain flow matching through the same head (abl_fm, 5k): 0/50 on all three tasks.

## 2. What did not fail

- **Inference and evaluation.** Xiatao's trained heads, converted and run through our `policy/eval.py`,
  score 251/400 = 62.7% [57.9, 67.3] (hkd) and 250/400 = 62.5% (btok) on his 8 tasks with his protocol,
  matching his 62.5% and 55.8% (30 per task). Open-loop MAE on OpenDrawer 0.089.
- **Data and backbone.** Regression through the same head and vision tower learns: 22/50 OpenDrawer at
  5k; 51.2% over 18 tasks at 300k (921/1800).
- **The loss as a ranking signal** (section 4).

## 3. The ladder

All rungs: 3 smoke tasks, seed 0, cameras left + right, recomputed quantiles, dispersive weight 0.25,
batch 256 as 64 x 4 accumulated micro-batches on one GPU (the same gradient as R0's 4-GPU DDP: each
micro-batch normalizes its own adaptive weight, as each rank did). Each rung adds one change to the one
above it. Scored every 5k steps, 50 episodes per task, 100 at the final step.

| rung | change | 5k | 10k | 15k | 20k |
|---|---|---|---|---|---|
| R0 mf_ddp4_bs256 | batch 256, no warmup, cosine to 0 (5k run) | 4/300 = 1.3% | | | |
| R1 mfx_r1_warm2k | + 2000-step warmup (5k run) | 11/300 = 3.7% [2.1, 6.4] | | | |
| R2 mfx_r2_const | + lr held at 1e-4 after warmup (20k run) | 4/150 = 2.7% | 14/150 = 9.3% | 23/150 = 15.3% | **78/300 = 26.0% [21.4, 31.2]** |
| R3 mfx_r3_shift4 | + shift4 time sampler | 9/150 = 6.0% | **23/150 = 15.3%** | 4/150 = 2.7% | 5/300 = 1.7% |
| R2f mfx_r2f_frozen | R2 + frozen public DINOv3 | 0/150 | 2/150 | 4/150 | 15/300 = 5.0% [3.1, 8.1] |
| R2w mfx_r2w_leftwrist | R2 with left + wrist cameras | 9/150 | 13/150 = 8.7% | stopped | stopped |

Per task at 20k, R2: OpenDrawer 41/100 [31.9, 50.8], TurnOnMicrowave 32/100 [23.7, 41.7],
PickPlace 5/100 [2.2, 11.2]. For scale only (different cameras, quantiles, split and batch): regression
sentence at 20k scored 46, 43 and 26 of 100 on the same three tasks.

**Probe on the same frames (one-step error / open-loop MAE):**

| checkpoint | 5k | 10k | 15k | 20k |
|---|---|---|---|---|
| R2 | 0.875 / 0.176 | 0.759 / 0.150 | 0.672 / 0.146 | **0.496 / 0.126** |
| R3 | **0.358 / 0.124** | **0.260 / 0.116** | 0.490 / 0.152 | 0.596 / 0.167 |
| R2f | 1.060 / 0.231 | 0.724 / 0.170 | 0.772 / 0.170 | 0.615 / 0.150 |
| R0 (5k) | 1.023 / 0.204 | | | |

**Training curves** (raw_mse = unweighted error against the MeanFlow target, median per 1k steps; it is
not comparable across samplers): R2 1.17 (1k), 1.49 (5k), 0.71 (10k), 0.70 (15k), 0.39 (20k). R3 1.17,
2.41 (5k), 1.72 (10k), then 11.7 (13k), 61 (14k), 111 (18k). R1 1.15 to 1.11 over 5k. No validation loss
exists: R0 trained on every demo, so every rung does too, and all probe numbers are on training frames.

**One-demo overfit** (OpenDrawer demo 0, left + wrist, shipped quantiles, batch 64, warmup 2000 + constant
lr, open-loop MAE on that demo with random / zero noise): R2 recipe 0.091 / 0.095 at 2k, **0.048 / 0.062 at
5k**; R3 recipe 0.095 / 0.095 at 2k, 0.109 / 0.099 at 5k (its loss blew up near 5k, raw_mse mean 4,138).
Before: 0.095 (overfit1_paper, 2k), regression 0.009. MeanFlow can now memorize a demo, though about 5x
less tightly than regression.

## 4. Loss-ranking check and runs from Xiatao's weights

Our MeanFlow loss (dispersive term off) on 256 frames, same draws for every model:

| checkpoint | MeanFlow loss | error vs true velocity at t > 0.7 | one-step error | zero_base |
|---|---|---|---|---|
| Xiatao hkd (62.7% on his 8 tasks) | **0.041** | 0.062 | 0.276 | 0.657 |
| Xiatao btok (62.5%) | 0.067 | 0.098 | 0.307 | 0.657 |
| run2 190k (ours, 18 tasks) | 0.153 | 0.244 | 0.481 | 0.570 |
| run1 20k | 0.205 | 0.343 | 0.814 | 0.627 |
| R0 5k | 0.205 | 0.352 | 1.023 | 0.627 |
| untrained, his layout | 1.572 | 1.570 | 1.591 | 0.586 |

The loss ranks the models as the simulator does. Our failed models were worst at the noise end (t near 1,
where one-step inference queries), which is what file 47's H1 predicted.

**600 steps of our training from his hkd head** (his 8 tasks, R2 settings, so lr only reached 3e-5 head and
1.5e-5 vision; left + wrist; one change per row from the first):

| run | MeanFlow loss | open-loop MAE | success, 100 per task (execute 8) |
|---|---|---|---|
| hkd as shipped | 0.041 | 0.089 | 231/400 = 57.8% [52.9, 62.5] (50 per task) |
| mfx_xia_hkd_r2 (vision fine-tuned, dispersive 0.25: our default) | 0.063 | 0.104 | 411/800 = 51.4% [47.9, 54.8] |
| mfx_xia_hkd_r2_nodisp (dispersive 0) | 0.060 | 0.100 | 430/800 = 53.8% [50.3, 57.2] |
| mfx_xia_hkd_r2_frozen (vision frozen) | **0.0415** | **0.091** | **462/800 = 57.8% [54.3, 61.1]** |

The training loop starts at his model's low loss and does not blow up, but fine-tuning the vision tower
moves it off its optimum within 600 steps (about 6 points, z about 2.6 for 411 vs 462 of 800). Freezing the
tower keeps it exactly at its shipped level.

## 5. Candidate causes, with the evidence for and against each

**Learning-rate schedule (cosine to zero over a short run). Most likely main cause.**
For: R2 (lr held at 1e-4 after warmup) is the only from-scratch MeanFlow run that learns to a usable level:
78/300 at 20k, rising steadily (4, 14, 23 of 150 at 5k, 10k, 15k), with the probe improving at every
checkpoint; its one-demo overfit reaches 0.048, half the old 0.095. Xiatao's message names the recipe
(warmup, "end learning rate 0.0001"). Against: R2 is no better than R0 or R1 at 5k (4/150 vs 4/300 and
11/300), so the schedule shows its effect only after 5k, and we have no batch-256 cosine run to 20k; the
gain at 20k could partly be samples seen (batch 256 x 20k) rather than the schedule. run1 (batch 64,
cosine, 20k) scored 0, which argues for the schedule but differs in batch too.

**Warmup alone. Small effect.**
For: R1 vs R0 at 5k, 11/300 vs 4/300 (intervals overlap: [2.1, 6.4] vs [0.5, 3.4]). Against: the effect is
within noise, and R1's raw_mse curve looks like R0's.

**Vision fine-tuning. Real, but a second-order cause for from-scratch training.**
For: 600 steps of fine-tuning cost Xiatao's head 51 of 800 episodes; frozen, it lost none. His heads were
trained on frozen tokens. Against: freezing the public DINOv3 tower from scratch (R2f) is worse than
fine-tuning it (15/300 vs 78/300 at 20k). His frozen tower is a pi0.5-distilled one, not the public one;
the public tower's features seem to need adapting, and regression adapts them without trouble.

**Time sampler (file 47, H1). Speeds early learning, then destabilizes.**
For: R3 has the best early numbers of any MeanFlow run here (one-step error 0.358 at 5k and 0.260 at 10k,
below the mean-action 0.627; 23/150 at 10k with OpenDrawer 16/50), and our failed models were worst at the
noise end. Against: R3's loss blows up after about 12k (raw_mse median 2 to 111) and its success falls to
5/300 at 20k; the one-demo R3 run blew up at about 5k. File 47 Sec. 4 item 9 suggests the iMF target or a
Pseudo-Huber loss for this. Not tried (MeanFlow work stopped by Adi's order).

**Text encoder (NeoBERT vs mmBERT-small). Not tested.**
Xiatao's heads use mmBERT-small. R2 learns with NeoBERT, so the text encoder is not needed to explain the
failure. No run isolates it.

**Batch size. Not the cause alone.**
R0 (batch 256, 5k) failed like run1 (batch 64), and its raw_mse matched (4k to 5k mean 1.185 vs 1.148).
R2 learns at batch 256; whether it would at batch 64 with the same schedule is not tested.

**Data normalization. Ruled out as the main cause.**
Shipped and recomputed quantiles are identical. Xiatao's heads score 62.7% under our rebuilt
normalization, and R2 learns under our normal one. Rare large z-scores still cause loss spikes (raw_mse
spikes in run2, R3).

**Dispersive term. Ruled out.**
Removing it (abl_nodisp before; mfx_xia_hkd_r2_nodisp now: 430 vs 411 of 800, inside the noise) does not
change the outcome.

## 6. What was not run

- Batch-256 cosine and warmup-plus-cosine runs to 20k (mfx_r0_20k, mfx_r1_20k): queued Nov 29 evening to
  separate schedule from samples seen, then stopped by Adi's order (STOP files; no scores counted here).
- R2w (left + wrist) past 10k: stopped. At 10k it was 13/150, level with R2's 14/150.
- More seeds. Every number above is one training seed.
- The full-length run Adi queued: `mfx_r2_full_all18` (R2 recipe, 18 tasks, 300k steps).

## 7. Track A, one line

MeanFlow trains here with Xiatao's schedule (warmup, then lr held at 1e-4): 26% on the smoke tasks at 20k
against 0 to 1% before. The system keeps the regression head (sentence, 3 seeds at 20k: drawer 53%, microwave 44%,
pick-place 22%) until the 18-task MeanFlow run finishes.
