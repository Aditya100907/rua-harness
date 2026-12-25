# Paper tables (hand-maintained; numbers from the CSVs in `results/`)

Success = episodes passed / episodes, 95% Wilson interval. Perfect commands = 3D targets from the simulator
labels (the policy side of the format question); the pointing model's commands are reported separately.
Last updated: Dec 19, 2026.

## Table 1. Command format, 18 RoboCasa tasks (target kitchens, 50 episodes per task, seeds 1000-1049)

Per training seed, at matched steps (150k).

| policy (format) | seed 0 | seed 1 | seed 2 | mean (range) |
|---|---|---|---|---|
| 3D point map + 3D target, 150k | 614/900 = 68% | 549/900 = 61% | 613/900 = 68% | 66% (61-68) |
| sentence, 150k | 430/900 = 48% | 250/900 = 28% | 238/900 = 26% | 34% (26-48) |
| sentence, 300k | 921/1800 = 51% (100 eps/task); same-code rescore 451/900 = 50% | 280/900 = 31% | 275/900 = 31% | 38% (31-51) |

- Same-seed paired (seed 0, 3D 200k vs sentence 300k, same code at eval): 611/900 vs 451/900, 234 gained / 74 lost.
- Seed spread is large for both formats: the sentence seed 0 retrained on current code reproduces seed 0 (50k: 313 vs 297 of 756 paired), so the spread is training noise, not a code change.
- Same-seed paired at 150k, 3D vs sentence: seed 0 258 gained / 74 lost; seed 1 354 / 55; seed 2 401 / 26. 3D wins on every seed; its seed spread (61-68) is much smaller than the sentence's (26-48).
- Sentence + point-map image without the 3D target (seed 0, 150k): 334/900 = 37% (Table 6); the gain comes from the 3D target.

Large-model reference: GR00T N1.5 (public checkpoint, 60k steps, trained on the same target human demos, sentence command), scored in our own evaluation on the same 900 (task, seed) pairs: **570/900 = 63.3% [60.1, 66.4]**.

| our policy, 150k | seed 0 / 1 / 2 | mean | GR00T only / ours only, per seed | exact McNemar p |
|---|---|---|---|---|
| 3D target, perfect | 614 / 549 / 613 | 65.8% | 123/167, 161/140, 123/166 | 0.011, 0.25, 0.013 |
| 3D target from the pointing model | 519 / 467 / 497 | 54.9% | 171/120, 210/107, 195/122 | 0.003, 8e-9, 5e-5 |
| sentence | 430 / 250 / 238 | 34.0% | 242/102, 370/50, 380/48 | < 1e-13 each |

- **Inputs differ beyond the command.** Our policy is given the task name, which picks the statistics (q01, q99) that scale its state and actions; GR00T uses one set for all tasks and gets only the sentence. Ours executes 8 of its 16 predicted actions from 2 cameras (the 3D rows also use depth), GR00T executes 16 from 3 cameras. Step limits are RoboCasa's per task and the same for both.
- Our 3D policy is level with GR00T only when it gets perfect (simulator) targets. With the pointing model's targets GR00T is ahead on every seed, by 8.4 points on average.
- NavigateKitchen is a large part of that gap (GR00T 21/50, ours 0 / 0 / 1: the destination is out of view at the start). Without it: 64.6% vs 58.1%.
- Size: the GR00T checkpoint holds 2,724M parameters; ours holds 195M (vision 88M, action head 107M), plus a frozen text encoder that is not stored in it.
- One GR00T checkpoint, so its training-seed spread is unknown. In its own harness it scores 64.8% (mean of 18 tasks, unpaired).

Published reference points (not paired with Table 1: different trial protocol and RoboCasa version):
- GR00T N1.5 trained on the same target human demos (500 per task), atomic-seen tasks: 60.6% (RoboCasa365, Table 2; 30 trials per task in 10 kitchens, RoboCasa 1.0.0). With 2000 h of pretraining plus target data: 68.5% (Table 11 per task).
- pi0.5 on RoboCasa365 is reported pretraining-only (39.6% atomic-seen), so it is not a matched-data row. The DEM paper (arXiv 2609.18374, Table I) reports pi0.5 54.6, GR00T N1.7 56.9 and DEM 55.6 after fine-tuning on 500 demos, by skill category only, RoboCasa version not stated.
- Wording: our 3D 3-seed mean (66%) is comparable to these numbers, not a paired comparison.

## Table 2 (paper plan of Dec 2). Camera input x command, 18 tasks x 50 (target kitchens, seeds 1000-1049), seed 0, 150k, mse

| input \ command | sentence | 3D point |
|---|---|---|
| RGB | 430/900 = 48% [45, 51] | 304/900 = 34% [31, 37] |
| depth (geometric image, no color) | 334/900 = 37% [34, 40] | 614/900 = 68% [65, 71] |

Caption: Success on the same 900 (task, seed) pairs. **Confound: the 3D command does not enter the same way in the two rows.** With RGB input the 3D point is appended to the language tokens (`points_3d_rgb`); with depth input it is drawn into the image as per-pixel distance-to-target channels plus height (`points_3d_dist`, no point tokens). The two depth cells also use different images: the sentence cell sees the xyz point map (`sentence_pm`), the 3D cell sees the distance + height image. So the right-hand column compares input and command channel together, and the 2x2 does not isolate an input x command interaction. The RGB + sentence cell was trained and scored on an older code commit (b180b55) than the other three (be9e099f); its seed 0 retrained on current code reproduced its level (Table 1 notes).

- Paired (wins/losses on the 900 pairs): depth + sentence vs RGB + sentence 94/190; RGB + 3D vs RGB + sentence 100/226; depth + 3D vs depth + sentence 322/42; depth + 3D vs RGB + 3D 352/42.
- Without color, pick-and-place collapses for the sentence policy (CounterToCabinet 22 -> 3, SinkToCounter 22 -> 2, ToasterToCounter 44 -> 9 of 50); the 3D target restores it (30, 33, 42).
- RGB + 3D is below depth + 3D on all 18 tasks and below RGB + sentence on 13 of 18; exact zeros (NavigateKitchen, TurnOffStove) were checked and are not wiring bugs (experiment log, Dec 4).
- One seed per cell. Per task: experiment log, Dec 4.

## Table 2. New kitchens (all-new layouts and styles), 18 tasks x 50, seeds 1000-1049

| policy | seed 0 | seed 1 |
|---|---|---|
| 3D, 150k | 460/899 = 51% | 394/900 = 44% |
| sentence | 219/899 = 24% (300k) | 93/900 = 10% (300k) |

## Table 3. Three-step chains (seeds 2000-2394; one seam rule: home, tuck the arm low, drive, home)

| chain | 3D + oracle base | sentence + oracle base | 3D + perception base (seen2) | 3D + perception base, tuned (cab vis 0.02 + facing snap) |
|---|---|---|---|---|
| cab (250) | 75/250 = 30% [25, 36] | 30/235 = 13% [9, 18] | 33/249 = 13% [10, 18] | 37/246 = 15% |
| fix (94) | 31/94 = 33% [24, 43] | 15/94 = 16% [10, 25] | 4/94 = 4% [2, 10] | 8/94 = 9% |
| sink (180) | 50/180 = 28% [22, 35] | 4/180 = 2% [1, 6] | 21/180 = 12% [8, 17] | 39/180 = 22% |

- Seed 0 policies (3D 240k, sentence 300k), perfect per-step 3D points for 3D. Ablation (no tuck): 3D oracle base cab 72/237, fix 10/94, sink 50/180.
- Paired 3D vs sentence (oracle base): cab 46/6, fix 25/9, sink 47/1.

## Table 3b. Three-step chains across training seeds (3D point map + 3D target, 150k; oracle base; one seam rule: home, tuck the arm low, drive, home; seeds 2000-2394)

| chain | seed 0 | seed 1 | seed 2 | mean (range) |
|---|---|---|---|---|
| cab (250) | 82/250 = 33% | 68/250 = 27% | 49/250 = 20% | 26% (20-33) |
| fix (94) | 35/94 = 37% | 26/94 = 28% | 14/94 = 15% | 27% (15-37) |
| sink (180) | 46/180 = 26% | 40/180 = 22% | 28/180 = 16% | 21% (16-26) |

- Same checkpoint step for all seeds (150k), so the seed effect is not a training-length effect. Seed 0 at 240k (Table 3): cab 30%, fix 33%, sink 28%.
- Seed 2 matches seed 0 on the 18 single tasks (68%, Table 1) but is lowest on every chain. Per-step rates show the loss is on steps after a seam (19-47 points below the same task's single-step rate for seed 2, 1-25 for seed 0). A replay test (all seeds from identical saved mid-chain states) is running.
- Two array tasks ran out of memory on 16 workers / 128 GB; their missing seeds were rerun with 8 workers / 192 GB and merged by seed.

## Table 4. Pick-place command components (3D 18-task policy 150k, PickPlaceCounterToCabinet, 50 episodes)

| grasp point | place point | success |
|---|---|---|
| perfect | perfect | 30/50 |
| perfect | perfect + 5 / 10 / 20 cm | 28 / 28 / 28 |
| pointer | perfect | 27/50 |
| pointer | cabinet face (perception) | 26/50 |
| pointer | pointer | 18/50 |

## Table 5. Control: is the 3D gain just being brought near the target? (seed 0, 50 episodes per task, seeds 1000-1049)

| task | sentence | scripted move to 8 cm short of the grasp point, then sentence | 3D (200k) |
|---|---|---|---|
| OpenDrawer | 33 | 0 | 42 |
| TurnOnMicrowave | 27 | 0 | 28 |
| PickPlaceCounterToCabinet | 21 | 22 | 32 |
| PickPlaceCounterToStove | 8 | 5 | 31 |

## Table 6. Is the 3D gain the image or the target? (18 tasks, seed 0, 150k, 900 paired episodes)

| image | command | success |
|---|---|---|
| RGB | sentence | 430/900 = 48% |
| point map (no color) | sentence | 334/900 = 37% |
| point map (no color) | sentence + 3D target | 614/900 = 68% |

Seed 1 of the middle row is queued. Pick-place drives the drop in the middle row (5 pick-place tasks: 132 -> 16 of 250).
