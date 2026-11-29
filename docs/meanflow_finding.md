# Why DEM's MeanFlow head does not train here (finding, Nov 29)

Status: DRAFT, ladder still running. Numbers marked "pending" fill in as checkpoints are scored.
Sources: `docs/research_journal.md` (entries Nov 27 and Nov 29), `docs/xiatao_weights.md`,
literature review file 47 (not in this repo). Terms: **MeanFlow** = DEM's one-step generative action head
and its loss; **R0** = our failed batch-256 MeanFlow run (mf_ddp4_bs256); **open-loop MAE** = mean absolute
error of the arm actions over the 8 executed steps on 150 training frames of OpenDrawer (raw units; the
per-task mean action scores 0.159); **one-step error** = squared error of the one-step sample against the
demo action in normalized space, on 256 frames of OpenDrawer and TurnOnMicrowave (predicting the mean
scores about 0.63 for our runs, 0.66 for Xiatao's).

## 1. What fails

- Our MeanFlow runs score near zero on the 3 smoke tasks: run1 (batch 64, 20k steps) 0/50 on drawer and
  pick-place at 5k and 10k, 7/100 microwave for f4 at 20k; run2 (18 tasks) 0/24 on each smoke task at 70k;
  R0 (batch 256, 5k) 0/100, 3/100, 1/100 (PickPlace, OpenDrawer, Microwave).
- Their actions are worse than predicting the mean: open-loop MAE 0.19 to 0.20 (R0 0.204, run1 20k 0.191).
  The output follows the sampling noise more than the inputs (R0: spread across noise 0.183 vs across
  frames 0.094).
- They could not memorize one demo: overfit1_paper (MeanFlow, 1 OpenDrawer demo, 2k steps) MAE 0.095,
  against 0.009 for regression on the same demo.
- Plain flow matching through the same head also failed (abl_fm, 5k: 0/50 on all three tasks).

## 2. What does not fail

- **Inference and evaluation.** Xiatao's two trained MeanFlow heads, converted into our format and run
  through our `policy/eval.py`, score 251/400 = 62.8% (hkd) and 250/400 = 62.5% (btok) on his 8 tasks with
  his protocol (execute 5), matching his own 62.5% and 55.8% (30 episodes per task). Open-loop MAE on
  OpenDrawer 0.089. So the sampler, normalization, cameras and action conversion at test time are right.
- **The data and the shared backbone.** Regression through the same head and vision tower learns: 22/50
  OpenDrawer at 5k, 51.2% over 18 tasks at 300k (921/1800).
- **Our loss as a ranking signal.** On the same 256 frames and the same random draws, our MeanFlow loss
  orders the models the way the simulator does (table in section 4).

## 3. The ladder (one change per rung, 3 smoke tasks, seed 0, batch 256 = 64 x 4 accumulated)

pending: final table at 5k / 10k / 15k / 20k with per-task counts, open-loop MAE and one-step error.

## 4. Loss-ranking check and the runs from Xiatao's weights

pending: probe table; 600-step runs from hkd (fine-tuned, frozen, no dispersive) with simulator scores.

## 5. Candidate causes, evidence for and against

pending.

## 6. Most likely cause

pending.
