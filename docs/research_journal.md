# Research journal

One entry per result: what was tested, the number with its episode count and interval, what it means, what it rules out. Newest last. Started Nov 27, 00:16.

## Nov 27, 00:16. Pre-gate checks
- **Tested:** replay of recorded demo actions (30 demos), the same through the evaluation loop (30), an untrained head (28 episodes).
- **Numbers:** replay 30/30; wiring 30/30; untrained 0/28 (95% interval 0 to 12%).
- **Means:** the action convention (LeRobot to robosuite reorder, gripper and base mode snapped to +-1), the state vector, the camera choice and flip, and the env construction all match the data. A trained checkpoint that scores 0 cannot be blamed on these.
- **Rules out:** absolute vs relative action mix-ups, wrong action order, wrong image orientation.

## Nov 27, 00:16. Training speed
- **Tested:** 300 steps, batch 64, 3 tasks, H100 (job 34841772).
- **Numbers:** 3.27 steps/s, 83% GPU busy, 0% data wait. L40S: 1.16 steps/s.
- **Means:** the paper's 300k steps take about 25 hours on one H100. The data loader is not the bottleneck. A 5k-step screening run on 3 tasks costs about 25 minutes of H100 time.

## Nov 27, 00:18. Commander smoke test (1 episode, a 50-step checkpoint, so success is not expected)
- **Tested:** the commander loop end to end on OpenDrawer seed 1000 (Claude Opus 5.5 through the CLI on the subscription).
- **Numbers:** 62 s wall, 11 turns, 283k input tokens (256k of them cache reads), 1.2k output tokens, $0.29 at list price. Two run_skill calls.
- **What it shows:** the agent first pointed at the drawer handle in the left camera; the lifted point was 81.5 cm from the handle, because the arm hides the handle in that view and the pixel's depth lands on the arm. Its second command used the right camera: 3.1 cm. The same occlusion shows in the depth re-render check (left camera fails the grasp-pixel test in 8 of 10 demos for the same reason).
- **Means:** pointing error depends heavily on the camera the agent picks. Worth telling the agent which camera sees the target better, or lifting from both cameras and taking the nearer consistent point. This goes into Part V's design.

## Nov 27, 06:30. First trained-policy numbers are near zero
- **Tested:** watcher evals (50 episodes per task, 100 at 20k) of run1_smoke (stock DEM, left+right) at 5k and 10k, run3 at 5k, f4_kv_text at 5k to 20k.
- **Numbers:** run1 5k: 0/50, 0/50, 0/50; run1 10k: 0/50 on all three. f4_kv_text 20k: PickPlace 0/100, OpenDrawer 0/100, TurnOnMicrowave 7/100 (7%, 95% CI 3 to 14%). Paper category numbers (18 tasks, 300k steps): drawers 79.5%, buttons 81.5%, pick-place 33.2%. Scripted oracle on the same seeds: 46%, 82%, 100%.
- **Renders checked clean** (img_rowdiff0 4 to 6). Video of an OpenDrawer failure: the arm moves down and right but never reaches the handle (min distance 41 to 79 cm).

## Nov 27, 06:45. Part K investigation: the model has not learned the actions
- **Open-loop on its own training frames (run1 20k, 150 frames per task):** MAE on the 8 executed arm actions: OpenDrawer 0.191, Microwave 0.191, PickPlace 0.233, versus 0.159 to 0.160 for always predicting the mean action and 0.05 to 0.06 for repeating the current action. Gripper sign agreement: 83%, 91%, 53% (chance on pick-place).
- **Conditioning check (OpenDrawer, 32 frames):** with fixed noise, predictions vary 0.088 across frames; on a fixed frame they vary 0.183 across noise draws. The noise dominates the output. With z0 = 0 the MAE is 0.129 (vs 0.155 for the mean action). Zeroing the images: 0.135 (images barely used). Zeroing the state: 0.245 (state used). Run2 at 70k (18 tasks): the same picture (0.093 vs 0.182).
- **Training log:** total loss falls from 0.74 to -0.6, but raw_mse (the flow-matching error) stays around 1 (0.6 to 2.0) for the whole run; the fall is the dispersive term (weight 0.25), which can be negative.
- **Normalization:** heavy tails in near-constant dims (PickPlace base action dim 2 has a q01..q99 range of 0.02, so rare base moves map to z-scores of 10+; base height in the state has ranges of 0.0001 to 0.007).
- **Rules out:** eval-time input mismatch (the model fails on training frames too); render corruption.
- **Live hypotheses, tested now:** (a) undertraining of the flow model, (b) dispersive term dominating, (c) batch 64 too small, (d) outliers from the quantile normalization, (e) head learning rate. Ablations abl_nodisp, abl_bs128, abl_clip3, abl_lrhead3e4 (5k steps, 3 tasks) against run1 5k; eval-only tests of run1 20k with z0 = 0 and with 4 sampling steps; a one-demo overfitting test on the Mac.

## Nov 27, 07:05. One-demo overfitting test (Mac, MPS)
- **Tested:** train on OpenDrawer demo 0 only (334 frames), batch 8, 400 steps (about 10 passes), recipe defaults (head lr 1e-4, dispersive 0.25); open-loop on that same demo.
- **Numbers:** raw_mse 1.20 to 0.69. Open-loop arm MAE 0.182 vs 0.157 for the mean action and 0.062 for repeating the current action. Gripper sign 66%.
- **Means:** the model cannot memorize one demo in 400 steps. Not decisive on its own: DEM's own toy test needs 1,200 steps at lr 3e-4 and batch 256 to contract onto a single 2-D point, so MeanFlow converges slowly. The DEM paper trained on 8 H100s for 300k steps, so its effective batch was likely 8x ours or more.
- **Next:** the same test with lr 3e-4 and no dispersive term (Mac, running); a 3,000-step, batch-64 version on Bouchet once SSH is back.

## Nov 27, 16:00. Sampling changes do not rescue the policy; more training alone does not either
- **Tested:** run1 20k evaluated with zero noise (deterministic) and with 4 MeanFlow steps; run2 (18 tasks) at 70k.
- **Numbers:** z0 = 0: PickPlace 0/30, Drawer 0/30, Microwave 0/30. nfe = 4: 0/30, 2/30 (7%), 2/30 (7%). run2 70k: 0/24, 0/24, 0/24.
- **Means:** the failure is not the one-step sampler (4 steps helps at most a few points) and not only the 3-task budget (run 2 at 70k steps on 18 tasks also fails). The training signal itself is the suspect.
- **raw_mse is spiky:** run 2's mean raw_mse over steps 50k to 55k is 35.8 (vs about 1 elsewhere). Rare samples with huge normalized targets, consistent with the near-constant dims whose q01..q99 range is tiny (PickPlace base action dim 2: range 0.02). These spikes may be what keeps the head from learning; the clip ablation tests part of this.

## Nov 27, 16:40. Objective tests (open-loop and conditioning, OpenDrawer training frames; arm MAE on the 8 executed steps)
| Checkpoint | What changed | Arm MAE | Mean-action MAE | Notes |
|---|---|---|---|---|
| overfit1_mse | regression, 1 demo, 2k steps, batch 64 | **0.009** | 0.157 | gripper 100%; memorized |
| overfit1_paper | MeanFlow, 1 demo, 2k steps, batch 64, left + wrist, shipped quantiles, head lr 1e-4 | 0.095 (random noise), 0.124 (zero noise) | 0.157 | gripper 92%; first MeanFlow model to beat the mean action |
| overfit1_meanflow | MeanFlow, 1 demo, 2k steps, batch 64, left + right, head lr 3e-4 | 0.210 | 0.157 | gripper 61% |
| abl_mse (3 tasks, 5k) | regression | 0.128 (zero noise) | 0.155 | input spread n/a (deterministic) |
| abl_fm (3 tasks, 5k) | plain flow matching, 10 steps | 0.145 (zero noise) | 0.155 | input spread 0.0125 vs noise 0.22 |
- **Means:** the data, vision and head pipeline can fit (regression memorizes a demo). MeanFlow can fit one demo with the paper's cameras and learning rate, but overfit1_paper and overfit1_meanflow differ in two things (cameras, head lr), so this does not yet say which one mattered. On 3 tasks at 5k steps, both new objectives are only slightly better than the mean action; whether that is enough to act in the simulator is what the gate evals decide.
- **mmBERT path:** the research-checkpoint converter and --init-from fine-tune run with mmBERT-small (384-d) tokens (job 34893756).

## Nov 27, 16:52. THE GATE PASSES with regression (abl_mse, 5k steps)
- **Tested:** abl_mse (objective mse = deterministic regression through the same DEM head; cameras left + right; recomputed quantiles; 3 smoke tasks; 5k steps; batch 64; seed 0), evaluated with zero noise, 50 episodes per task, seeds 1000 to 1049 (job 34893757).
- **Numbers:** OpenDrawer **22/50 (44%, 95% CI 31 to 58%)**; PickPlaceCounterToCabinet 0/50; TurnOnMicrowave 0/50.
- **Checked before believing it:** 50 rows, zero noise recorded, renders clean (img_rowdiff0 4.3 to 4.6), successes end at steps 210 to 290 (demo lengths 200 to 430), the success video shows the arm reaching the lower cabinet and the drawer pulled out.
- **Means:** with the same data, vision, head and eval code, replacing MeanFlow by regression turns 0% into 44% on the drawer after only 5k steps, where MeanFlow had 0% at 20k (run1) and at 70k (run2). The pipeline was never the problem; MeanFlow's optimization in our setup is. The gate rule (beat 20% on OpenDrawer or TurnOnMicrowave) is met.
- **Still to see:** abl_fm (plain flow matching, 10 steps) gate numbers; then choose the objective (fm if close, per Adi).

## Nov 27, 16:54. Objective chosen: mse (regression)
- **abl_fm (plain flow matching, 5k steps, 10 sampling steps), 50 episodes per task:** PickPlace 0/50, OpenDrawer 0/50, TurnOnMicrowave 0/50. abl_mse at the same steps: 0/50, 22/50, 0/50. Not close, so the format study runs on mse (Adi's rule: prefer fm only if close). fs_fm_sentence keeps training to 20k with the format-study settings, to see whether fm catches up with more steps.
- **Format study launched** (watcher queue, one GPU each, 3 smoke tasks, 20k steps, seed 0, held-out-50 split, left + wrist, shipped quantiles, objective mse): sentence (fs_mse_sentence, already running), kv_text, points_2d, points_3d_rgb, points_3d, pose_path; then the 18-task sentence run (300k steps). No format result counts until it is scored with the same protocol; each is scored every 5k steps, 50 episodes per task (100 at 20k).

## Nov 27, 17:01. MeanFlow batch-size test (priority 4): bigger batch does not fix MeanFlow at 5k
- **Tested:** mf_ddp4_bs256: MeanFlow, 4 GPUs x 64 = global batch 256, 3 smoke tasks, 5k steps, seed 0, left + right cameras, recomputed quantiles. Only change vs run1_smoke at 5k: the global batch (64 -> 256).
- **raw_mse over steps 4k to 5k:** run1 mean 1.148 / median 0.894; batch 256 mean 1.185 / median 0.804 (51 logs each). Barely different.
- **Conditioning check (OpenDrawer, 32 frames):** MAE with zero noise 0.152 vs 0.155 for the mean action (run1 5k: 0.151). Input spread with fixed noise 0.094 (run1 5k: 0.060); noise spread 0.183 (run1 5k: 0.230). Zeroing the images raises MAE to 0.171 (images used a little more than before).
- **Answer:** no. With a 4x larger batch, neither raw_mse nor the conditioning check beats the mean action at 5k steps. The output depends on the inputs somewhat more, but is still dominated by the sampling noise. For contrast, regression at 5k with batch 64 scores 22/50 on OpenDrawer. Simulator eval of this checkpoint (50 episodes per task) is running (34894664) for the record. Per Adi's rule, no other MeanFlow run is launched.

## Nov 27, 17:26. Determinism fix does not change the gate score
- **Tested:** abl_mse 5k on OpenDrawer, seeds 1000 to 1049, 50 episodes each: the original run (no fix), a second no-fix run, and a run with HexaShell's counter-region fix (policy/determinism.py).
- **Numbers:** original 22/50 (44%); no-fix rerun 22/50 (44%); with fix 21/50 (42%, 95% CI 29 to 56%). Per-seed agreement with the original: no-fix rerun 48/50, with fix 47/50. Without the fix, 1 of 50 OpenDrawer scenes changed between runs (a different instruction).
- **Scene test (separate processes, seeds 1000 to 1004):** without the fix, PickPlaceCounterToCabinet rebuilt differently for 3 of 5 seeds (seed 1003: different layout and target object), OpenDrawer for 1 of 5; with the fix, all identical.
- **Means:** the fix matters for reproducibility (especially pick-place) but does not move the OpenDrawer number beyond noise; the gate still passes with it. Every eval after about 17:25 uses it (on by default); results before that ran without it.

## Nov 27, 17:28. Format study, first score: sentence arm at 5k
- **Tested:** fs_mse_sentence (regression; cameras left + wrist; shipped quantiles; held-out-50 split; seed 0; 5k of 20k steps), 50 episodes per task, seeds 1000 to 1049, with the determinism fix (watcher eval 34895234).
- **Numbers:** OpenDrawer 8/50 (16%, 95% CI 8 to 29%); PickPlaceCounterToCabinet 5/50 (10%, 4 to 21%); TurnOnMicrowave 4/50 (8%, 3 to 19%). First pick-place and microwave successes of any learned policy here.
- **Compared with abl_mse at 5k** (left + right, recomputed quantiles, all demos, no determinism fix): 22/50, 0/50, 0/50. Not a clean comparison: cameras, quantile source, training split and the determinism fix all differ (quantiles were shown identical; the fix moved OpenDrawer by 1 episode). The camera change is the likely cause of the shift, but this is not tested as one change.
- **Counts toward the format study** (gate passed; same protocol for every format). 10k scoring running (34896150).

## Nov 27, 18:00. Format study, early scores (one seed; 50 episodes per task; determinism fix on)
| Format, step | OpenDrawer | PickPlace | Microwave |
|---|---|---|---|
| sentence 5k | 8/50 (16%) | 5/50 (10%) | 4/50 (8%) |
| sentence 10k | 10/50 (20%) | 8/50 (16%) | 10/50 (20%) |
| sentence 15k | 25/50 (50%) | 14/50 (28%) | 26/50 (52%) |
| kv_text 5k | 20/50 (40%) | 4/50 (8%) | 5/50 (10%) |
| points_2d 5k | 28/50 (56%) | 6/50 (12%) | 1/50 (2%) |
- 95% CIs at 5k on OpenDrawer: sentence 8 to 29%, kv_text 27 to 54%, points_2d 42 to 69%: the drawer intervals for kv_text and points_2d clear sentence's at 5k. One seed and an early checkpoint, so a hint, not a finding. On the microwave and pick-place, the 5k differences are inside the noise.
- sentence improves fast between 10k and 15k (drawer 20% to 50%, microwave 20% to 52%); 20k scoring is running.
- Seeds before belief: queued fs_mse_sentence_seed1 (same settings, seed 1) on the free GPU.

## Nov 27, 18:35. Sentence arm final (20k, 100 episodes per task) and 10k scores for kv_text and points_2d
| Format, step | OpenDrawer | PickPlace | Microwave |
|---|---|---|---|
| sentence 20k (final) | 46/100 (46%, 36 to 56%) | 26/100 (26%, 18 to 35%) | 43/100 (43%, 34 to 53%) |
| kv_text 10k | 33/50 (66%, 52 to 78%) | running | 18/50 (36%, 24 to 50%) |
| points_2d 10k | 25/50 (50%, 37 to 63%) | running | 15/50 (30%, 19 to 44%) |
- Stock-sentence regression policy, one seed, 3 tasks, 20k steps, left + wrist: 46%, 26%, 43%. DEM paper category numbers (18 tasks, 300k steps, MeanFlow): drawers 79.5%, pick-place 33.2%, buttons 81.5%. Scripted oracle on the same seeds: 46%, 82%, 100% (pick, drawer, microwave). The learned policy now beats the scripted oracle on nothing except tying pick-place; it is still below it on drawer and microwave.
- sentence 20k vs 15k: drawer 46% vs 50%, microwave 43% vs 52%, inside the noise (100 vs 50 episodes).
- kv_text at 10k already scores 66% on the drawer (vs sentence 46% at 20k; intervals 52 to 78% vs 36 to 56% just overlap). Hint only: one seed, different step counts.

## Nov 27, 18:55. More early scores
| Format, step | OpenDrawer | PickPlace | Microwave |
|---|---|---|---|
| kv_text 10k | 33/50 | 9/50 | 18/50 |
| points_2d 10k | 25/50 | 6/50 | 15/50 |
| points_3d_rgb 5k | 10/50 | 0/50 | 0/50 |
| pose_path 5k (held-out demo scenes, demo's own future path) | 5/50 | 1/50 | 4/50 |
- The two formats that add learned point or path tokens start slower than the text and drawn-point formats (5k, one seed). Their new MLP starts from scratch while everything else is shared, so check again at 20k before reading anything into it.
- pose_path is scored on a different protocol (held-out demo scenes with the demo's future path), so its numbers are not directly comparable with the others' fresh-seed scenes.

## Nov 28, 13:32. FORMAT STUDY RESULTS (3 smoke tasks, regression objective, 20k steps, 100 episodes per seed per task, determinism fix on)
Settings shared by every run: left + wrist cameras, shipped quantiles, held-out-50 split, batch 64, seed 0 unless noted. Brackets: pooled Wilson 95% CI.
| Format | Seeds | OpenDrawer | PickPlace | Microwave |
|---|---|---|---|---|
| sentence | 3 | 53% (48 to 59); per seed 47, 67, 46 | 22% (17 to 27); 11, 28, 26 | 44% (39 to 50); 45, 45, 43 |
| kv_text | 3 | 55% (49 to 60); 52, 51, 61 | 23% (19 to 28); 24, 31, 15 | 48% (42 to 53); 56, 41, 46 |
| points_2d | 3 | **65% (59 to 70)**; 64, 69, 62 | 23% (19 to 28); 22, 28, 20 | **56% (51 to 62)**; 65, 60, 44 |
| pose_path (held-out demo scenes, demo's own path) | 1 | 56% | 16% | 38% |
| points_3d (point map + point tokens) | 1 | 41% | 12% | 18% |
| points_3d_rgb (color + point tokens) | 1 | 33% | 7% | 25% |
- **points_2d beats sentence** on the microwave (intervals clear) and on the drawer (intervals just touch at 0.59); same on pick-place. kv_text is not different from sentence anywhere.
- **Learned point tokens (points_3d, points_3d_rgb) are worse** than sentence at 20k (one seed): the new token MLP may need more steps, or the point carries little the image does not.

## Nov 28, 13:32. Part N sweeps (points formats, final checkpoints, 50 episodes per mode per task)
- **N1 point error (0, 1, 2, 5, 10 cm):** almost flat. points_2d seed 0 drawer 37, 37, 37, 36, 36 of 50; microwave 32, 31, 29, 31, 26; pick-place 15, 17, 19, 11, 11. Same flatness for the other seeds and for points_3d / points_3d_rgb.
- **N2 distractor point (pick-place):** with the grasp point placed on a distractor object, the gripper came within 5 cm of the distractor in 5, 1, 4 of 50 episodes (points_2d seeds 0, 1, 2), 1 (points_3d), 2 (points_3d_rgb), and within 5 cm of the true target in 18, 27, 10, 11, 17. With the correct point, within 5 cm of the target in 31, 26, 30, 11, 19. **The policies do not follow the point to a different object; they follow the name and the image.** The wrong point does lower reaching of the true object (points_2d seed 2: 30 to 10).
- **N3 dropped fields:** dropping the object name or renaming it to "thing" collapses OpenDrawer for points_2d seeds 0 and 2 (37 to 2, 36 to 0) and for points_3d / points_3d_rgb (to 0), but not seed 1 (28 to 24). Dropping the point: drawer 37 to 17 (seed 0), 36 to 5 (seed 2), 28 to 29 (seed 1). Dropping the source name: no change.
- **Means:** in this training setup the policy uses the text far more than the point. Points help success on the drawer and microwave (seen in the format table), but they do not steer the policy to a different object. Point accuracy beyond about 10 cm is not the bottleneck, so an agent's pointing error (commander smoke test: 3 cm with a clear view) is not what would limit it. Caveat: training points come from the demo's own target, so the point and the name never disagree in training; the policy has no reason to prefer the point. A training set with look-alike distractors (Part Y) is the test of whether points can carry the choice.

## Nov 28, 13:32. 18-task stock run (sentence, regression, left + wrist, 300k steps, one seed)
- Mean success over 18 tasks: 50k 37.0% (333/900), 100k 40.8%, 150k 47.8%, 200k 47.9%, 250k 49.8%, 300k **51.2% (921/1800)**. DEM paper (MeanFlow): 55.6%.
- Per task at 300k (100 episodes each): OpenStandMixerHead 88, PickPlaceToasterToCounter 81, OpenCabinet 78, TurnOnElectricKettle 78, TurnOnSinkFaucet 75, OpenDrawer 73, SlideDishwasherRack 64, CloseToasterOvenDoor 61, CloseFridge 60, PickPlaceSinkToCounter 51, TurnOnMicrowave 51, CoffeeSetupMug 48, PickPlaceCounterToCabinet 41, PickPlaceDrawerToCounter 25, TurnOffStove 21, PickPlaceCounterToStove 16, CloseBlenderLid 10, NavigateKitchen 0.
- **Means:** with regression in place of MeanFlow, DEM on our pipeline comes within 4.4 points of the paper's 18-task number. Training on all 18 tasks also helps the smoke tasks a lot (OpenDrawer 73% vs 46 to 67% for 3-task runs; pick-place 41% vs 11 to 28%).

## Nov 28, 14:30. Relabel to test-time points: how far the old training points were
- Grasp-point shift, hindsight (gripper-close) label vs test-time perfect command, all demos: PickPlaceCounterToCabinet median 2.3 to 2.8 cm per chunk (p95 up to 8.6, max 15.9); OpenDrawer median 2.4 to 3.1 cm (max 6.6); **TurnOnMicrowave median 18.8 to 22.1 cm (p95 32 to 38, max 44)**.
- **Means:** for the microwave, the old point formats were trained with points about 20 cm from the start button, the point they got at test. The old microwave scores of point formats (points_2d 56%, points_3d 18%, points_3d_rgb 25%) were measured under that mismatch and do not count. The relabelled runs (P0) are the clean comparison.

## Nov 28, 14:42. First agent-written commands (open model, pilot)
- **Tested:** Qwen3-VL-8B-Instruct (vLLM on Bouchet, free) as the commander: it sees the left, right and wrist images and writes one command (names plus a pixel per object), lifted to 3D with depth; up to 6 calls per episode. Checkpoints: fs_mse_sentence and fs_mse_points_2d (seed 0, 20k, **old labels**). 10 episodes per smoke task, seeds 1000 to 1009. Perfect-command success on the same checkpoints and seeds for comparison.
| Checkpoint | Drawer | PickPlace | Microwave | Total | Perfect commands |
|---|---|---|---|---|---|
| sentence | 2/10 | 2/10 | 1/10 | 5/30 | 10/30 |
| points_2d | 0/10 | 0/10 | 6/10 | 6/30 | 17/30 |
- Commander pointing error (grasp point vs ground truth, median): drawer 15.2 to 16.5 cm, pick-place 15.3 cm, microwave 9.8 cm. Median 1 to 2 model calls and 1.3k to 3.5k input tokens per episode; 2 to 3.5 minutes per episode on CPU nodes.
- **Means (pilot, one seed, n=10 per cell):** with perfect commands points_2d leads sentence 17 to 10; with the agent writing the commands they tie (6 vs 5). points_2d holds on the microwave, where the agent's error is about 10 cm, and collapses on the drawer and pick-place, where it is about 15 cm, consistent with the capture radius seen in the tolerance sweep (drawer seed 0: 37/50 at up to 10 cm, 28/50 at 20 cm, 13/50 at 40 cm). This is the pattern the research predicted (coordinate formats lose more under a real writer). Sentence also drops (10 to 5), likely because the agent's wording differs from the training instructions.
- **Next:** repeat on the relabelled checkpoints (P0) and with the P-2 drawing; add the decode-first snap row (P8) on the logged commands; more episodes.

## Nov 28, 14:50. Twin-distractor training data for PickPlaceCounterToCabinet (backlog 1)
- **What:** every demo re-rendered with an exact copy (same model file) of its target object standing on the same counter, 15 to 60 cm away, never touched by the demo's robot or carried object. The instruction ("Pick the honey bottle...") now fits two objects; the label points stay on the true one. Virtual task `PickPlaceCounterToCabinetTwin`: same parquet and instructions, own frame store (left, right, wrist at 256) and labels. Details: docs/twin_data.md.
- **Counts:** 496 of 502 demos have a twin (493 first pass, 3 more in a relaxed pass that allows 60 cm and the right camera); 6 failed (no spot with the twin in view, mostly small objects or crowded counters) and keep their stock frames, left out of the episode lists. Training list 446 demos (runs/twin_train.json), held-out evaluation scenes 50 (runs/twin_heldout50.json).
- **Checks:** original bodies replay exactly (max error 0.0 mm over all demos; same kinematic tree and joint values); the twin never moves in the replays; at frame 0 the twin covers a median of 189 left-camera, 138 right and 547 wrist pixels (first pass); demo 3's recorded actions still succeed with the twin present as a free body.
- **Cost:** median 89 s per demo on a day CPU node (left, right, wrist), 12.8 CPU-hours, 51 array jobs (34967024, 34967215), relaxed pass 34970787, merge 34972030.
- **Next:** train sentence and points_2d on the twin task (and on twin + stock), then score on twin scenes with the correct point and with the point on the twin (`--twin-point`). The question: does the point decide which copy the gripper goes to once training forces it to.

### Sat Nov 28 15:11 Snap control, first batch (Qwen3-VL-8B commander, points_2d 20k checkpoint, old labels, 10 episodes, seeds 1000-1009)
- TurnOnMicrowave: snap 9/10, no snap 6/10, sentence checkpoint 1/10. **Not a valid snap result:** for fixture tasks the snap had only one candidate (the true button), so it gave the policy the perfect point. Every snap was marked on-target. Read it as "agent text plus perfect point" on microwave.
- Fixed (commit 69e0c3d): fixture tasks now snap among every handle, button, knob and lever in the kitchen (92 candidates in a microwave kitchen, 5 drawer handles in a drawer kitchen). Microwave rerun submitted (34973921). Drawer and pick-place snap results are still running; those tasks already had real candidate sets (other drawers, other objects).

### Sat Nov 28 15:32 Snap control complete (Qwen3-VL-8B, points_2d 20k, old labels, 10 episodes per task, seeds 1000-1009)
| Task | No snap | Snap | Snap on true target | Perfect commands (same checkpoint, 100 eps) |
|---|---|---|---|---|
| PickPlaceCounterToCabinet | 0/10 | 0/10 | 13/22 calls | 23% |
| OpenDrawer | 0/10 | 0/10 | 10/10 (0.0 cm error) | 65% |
| TurnOnMicrowave (all fixture parts as candidates) | 6/10 | 8/10 | 15/20 | 56% |
- **Drawer: the point was exact and the policy still failed 10/10.** The agent wrote "skill open object drawer handle" (3), "left drawer handle" (4), "right drawer handle" (2) and "right drawer" (1); training only saw "skill open object drawer". So the agent's wording, not its pointing, sinks the drawer. Test running: perfect commands with the agent's names swapped in (--rename drawer_handle / left_drawer_handle / right_drawer, 50 eps, points_2d and sentence 20k checkpoints; the sentence rows should not change because rename applies to the structured text only).
- Microwave: the agent wrote "start button" (training: "microwave start button"), close enough; snapping raised 6/10 to 8/10 (n=10, not significant).
- Pick-place: 0/10 either way; the snap reached the true object in only 13 of 22 calls, so the agent named or pointed at the wrong thing.

### Sat Nov 28 15:41 P-1 result: which drawer was opened (OpenDrawer, 20k checkpoints, old labels, 100 episodes each, 5 to 31 drawers per kitchen, median 15)
| Run | target | none | wrong | partial |
|---|---|---|---|---|
| points_2d s0 / s1 / s2 | 69 / 62 / 64 | 31 / 32 / 35 | 0 / 3 / 0 | 0 / 3 / 1 |
| sentence s0 / s1 / s2 | 46 / 47 / 67 | 52 / 50 / 32 | 0 / 0 / 0 | 2 / 3 / 1 |
- Wrong-drawer openings are 0 to 3 in 100 for both formats. Failures are "nothing opened" (reach and pull), not choosing the wrong drawer. Classes: target >= 0.95 open; wrong = another drawer more open than the target and >= 0.1; partial = target 0.1 to 0.95.
- So the drawn point's gain on the drawer (mean 65 vs 53 over seeds) is an execution gain (where to put the gripper), not a referent gain. Caveat: the sentence says "the left/right drawer"; a scene where the text cannot pick out the drawer would be needed to test the referent role (twin scenes do this for pick-place).

### Sat Nov 28 16:30 Held-out object split v1 is leaky; v2 built (Adi's item 4)
- **Leak 1, other tasks:** v1 drew held-out categories from PickPlaceCounterToCabinet and filtered only that task's demos. The same objects stand in OpenDrawer, TurnOnMicrowave and the other tasks' training scenes as distractors.
- **Leak 2, kitchen decor (found while building v2):** every kitchen holds object-zoo meshes placed as fixtures (spice jars of cinnamon, paprika and turmeric, salt and pepper shakers, glass cups, oil and vinegar bottles, jars, soap dispensers, digital scales, fruit bowls). They are in the model XML, not in ep_meta object_cfgs, so v1 never saw them. v1 held out cinnamon and salt_and_pepper_shaker, which nearly every training scene shows.
- **So every v1 result (f5_mse_points_2d_objsplit, f5_mse_sentence_objsplit) is rough (leaky split v1).** The tables say so. It does not count toward the generalization claim or frontier gate 2.
- **v2:** one held-out set over all 18 tasks' scenes (decor included), near-twins out of training, test scenes with a familiar object on the target's usual spot or next to the target out. Rules and counts: docs/heldout_split.md. The gen_* runs are re-queued on it as gen_v2_*.

### Sat Nov 28 16:21 Agent wording with perfect points (OpenDrawer, 20k checkpoints, old labels, 50 episodes, seeds 1000-1049)
| Object name in the structured command | points_2d seed 0 | sentence seed 0 (control: rename does not touch its text) |
|---|---|---|
| "drawer" (training wording; err0 sweep, same seeds) | 37/50 | 24/50 (format study 46/100) |
| "drawer handle" | 17/50 | 24/50 |
| "right drawer" | 21/50 | 24/50 |
| "left drawer handle" | **0/50** | 24/50 |
- With the point exact, changing only the name the agent used cuts drawer success from 37/50 to 0 to 21/50. The sentence control is unchanged, as it should be, so the drop is the name. Same finding as the snap control (agent: "drawer handle", "left drawer handle"), now without any LLM.
- "left drawer handle" at 0/50 suggests a side word the policy reads as a direction or a different drawer; to check against which side the target drawer is on.
### Composite chaining works mechanically (PrepareCoffee, 18-task sentence policy at 300k, policy alone with scripted subtask sentences, 2 episodes): 4 of 4 segments ran each time, 0/2 composite success. First real composite number needs more episodes; queue a 20-episode CPU batch over a few composite tasks.
### Early scores: tw_sentence 5k (drawer 5/50, pick-place 3/50, microwave 0/50; twin scenes 2/50, went to target 14, neither 36). namedrop points_2d 15k: drawer 37, pick-place 15, microwave 29 of 50. objsplit v1 points_2d 15k (rough, leaky split): drawer 36, pick-place 13, microwave 14 of 50.

### Sat Nov 28 16:42 Composite, policy alone (PrepareCoffee, 18-task sentence policy at 300k, scripted subtask sentences from the demo labels, 20 demo scenes): 0/20
- Plausible: atomic CoffeeSetupMug is 14/50 for this policy, and the composite adds a pick from a cabinet (not in training) and a button press.
- The per-segment stage column was not valid (the RoboCasa labeler was called once per segment, not every step; all 20 episodes showed the same stages). The chain also ran the demos' closing "task complete" label as a command. Both fixed (commit above); rerun of the 20 episodes submitted to get where chains break.

### Sat Nov 28 17:12 Twin scenes, first scores (tw_sentence at 15k, 50 held-out twin scenes, PickPlaceCounterToCabinetTwin)
- Point on target: 7/50; went to target 19, twin 1, neither 30. Point on the twin (conflict): 7/50, identical rows. A sentence policy ignores points, so identical is the expected sanity result.
- **Position prior:** with no way to tell the copies apart from text, the sentence policy still reaches the true target 19 to 1. The twin is placed off the demonstrator's path (>= 10 cm from every gripper position in the demo, 15 to 45 cm from the target), so a policy that goes where demos go reaches the target. The conflict test therefore asks points_2d to overcome a strong habit, and the text-only baseline for "went to twin" is about 1 in 20, not 1 in 2. For the gate (point followed in >= 50% of twin conflicts) this makes the bar harder, not easier. A fairer referent test would also include scenes where the twin sits on the demo path and the target is moved off it (swap roles); noted as a follow-up.
- Stock-task scores of tw_sentence 15k: drawer 23/50, pick-place 17/50, microwave 9/50. tw_points_2d 5k microwave 16/50.

### Sat Nov 28 17:17 System benchmark, condition (b) policy alone in William's setup (HexaShell 0a2099b, RoboCasa b4684e6, pretrain split, seeds 1000-1009, one scripted run_skill per episode, CPU float64)
| Checkpoint | OpenDrawer | PickPlace | Microwave | All | William's 7 OpenDrawer seeds |
|---|---|---|---|---|---|
| sentence all18 300k | 4/10 | 3/10 | 0/10 | 7/30 | 2/7 |
| sentence smoke 20k | 1/10 | 1/10 | 0/10 | 2/30 | 1/7 |
- Agent alone (William, same seeds): 0/7 so far on OpenDrawer. The same all18 checkpoint scores 73%, 41%, 51% on these tasks on the target split: pretrain kitchens (layouts up to 56) are outside training. 10 episodes per task: 4/10 has a 95% interval of about 17 to 69%.
- (c) agent plus policy: smoke episode (OpenDrawer seed 1000) queued for the first free GPU (34982918), then the 7 seeds, then 30.

### Sat Nov 28 18:13 Agent plus policy in William's setup, first episodes (OpenDrawer, pretrain, Qwen3.8-Flash-Next via ycrc-llm, reasoning high, 18-task sentence policy on CPU)
| Seed | Prompt | Result | run_skill calls (words, when) | Replies | Prompt / completion tokens | Wall s |
|---|---|---|---|---|---|---|
| 1000 | v1 | fail, 750 steps | 1 ("Open the drawer.", at step 250, 500 steps) | 20 | 277k / 30k | 537 |
| 1000 | v2 (pass the task sentence) | fail, 750 steps | 1 ("Open the left drawer.", at step about 350, 400 steps) | 29 | 470k / 71k | 1339 |
- Policy alone on seed 1000 also fails (opens on 1002, 1004, 1007, 1009 of 1000-1009). Agent alone (William) 0/7 on 1000-1006.
- The agent explores and drives the arm by hand first, then hands over late with half or less of the budget. Wall time is dominated by the hosted model (about 20 to 46 s per reply with reasoning high).
- Prompt v2 fixed the wording (the task's own sentence reaches the policy). Seeds 1001-1006 running (job 34983967).

## Sun Nov 29 04:00. Results collected since Nov 28 18:00 (all CSVs synced from Bouchet; 95% Wilson intervals; "s0/s1/s2" are training seeds)

### Generalization on split v2 (gen_v2_*; PickPlaceCounterToCabinet held-out val half, 35 scenes; docs/heldout_split.md)
Perfect commands, 20k checkpoints. "Seen" is the ordinary 100-episode pick-place evaluation of the same checkpoint. nd30 = 30% name dropout in training, nd0 = none.
| Run | Seen pick-place | Held-out val | Ratio | +1 cm | +3 cm | +5 cm | name dropped | name dropped, +3 cm |
|---|---|---|---|---|---|---|---|---|
| points_2d nd30, 3 seeds pooled | 83/300, 27.7% [23, 33] | 28/105, 26.7% [19, 36] | 0.96 | 29/105 | 23/105 | 19/105 | 32/105 | 25/105 |
| per seed s0 / s1 / s2 | 20 / 34 / 29 of 100 | 7 / 14 / 7 of 35 | 1.00 / 1.18 / 0.69 | 10 / 11 / 8 | 7 / 12 / 4 | 3 / 10 / 6 | 9 / 13 / 10 | 3 / 13 / 9 |
| points_2d nd0, 1 seed | 29/100 [21, 39] | 4/35, 11.4% [5, 26] | 0.39 | 4 | 5 | 3 | 3 | 4 |
| sentence, 1 seed | 20/100 [13, 29] | 3/35, 8.6% [3, 22] | 0.43 | 2 | 6 | 6 | 6 | 3 |
- With name dropout the policy does as well on held-out objects as on seen ones (seed mean ratio 0.96, range 0.69 to 1.18); without it, and with the sentence, held-out success is under half of seen. Frontier gate 2 (>= 0.5) holds for points_2d nd30 on the val half, 3 seeds.
- Noise floor: the sentence checkpoint ignores points, yet its held-out count moves between 2 and 6 of 35 across the point-error rows. Differences of 4 episodes in one cell are noise.
- Removing the name costs nothing on held-out objects for nd30 (32/105 vs 28/105); pointing error does (5 cm: 19/105). On seen tasks nd30 drop_name equals perfect (s0 72 vs 69 of 150), so dropout removed the name dependence seen before.
- Cross-class distractor point (seen scenes): pick-place success falls to 5/150 for nd30, and the gripper reaches the commanded distractor in 17/150 (10, 2, 5 per seed).
- Not run: the locked test half. 35-scene val only; 3 seeds only for nd30.

### Twin scenes, level L3, and the twin-point conflict (tw_*, 50 held-out twin scenes, 20k checkpoints; docs/twin_data.md)
| Run (3 seeds) | L3 success, point on target | Conflict: point on twin, went to twin / target / neither | Point followed (twin / (twin + target)) |
|---|---|---|---|
| tw_points_2d | 50/150, 33.3% [26, 41] (26, 12, 12) | 45 / 7 / 98 (s0 20/2, s1 11/3, s2 14/2) | 45/52, 86.5% [75, 93]; per seed 91, 79, 88% |
| tw_sentence | 21/150, 14.0% [9, 20] (5, 9, 7) | 6 / 59 / 85 | 6/65, 9.2% [4, 19] |
| tw_sentence_spatial (spatial word for the commanded copy) | 29/150, 19.3% [14, 26] (7, 11, 11) | 4 / 61 / 85 | 4/65, 6% |
- Twin training made the 2D point decide which copy the gripper goes to: when the point is moved to the twin, the gripper goes to the twin in 45 of the 52 episodes where it reaches either copy, against 6 of 65 for the sentence policy, which keeps its path prior. This is the first result where the point overrides the name and the habit.
- But the gripper reaches either copy in only 52 of 150 conflict episodes, so "point followed" is 30% [23, 38] of all episodes. The gate counts the decided episodes, the same definition as the text baseline's "1 of 20". Both numbers go in the paper.
- Spatial words ("the left honey bottle") do not steer the sentence policy (4 of 65 to the named copy) and add little at L3 (29 vs 21 of 150).
- Cross-class effect: on stock scenes tw_points_2d follows a point to a different-class distractor in 31/100 episodes (s0 16, s1 15; 31 of 46 decided) against 0 to 10 of 50 for the stock-trained checkpoints. Twin training transfers some point following to cross-class conflicts. Reported separately, as Adi asked.
- On stock tasks, tw_points_2d 20k scores 136, 119, 140 of 300 (45, 40, 47%), close to fs_mse_points_2d (52, 42, 50%).

### Diffusion Policy baseline (dp_smoke x3, dp_all18; docs/diffusion_policy.md)
- 3 smoke tasks, 20k, 3 seeds: drawer 38/300, pick-place 2/300, microwave 34/300; 74/900, 8.2% [7, 10]. Per seed 8.3, 8.0, 8.3%. DEM sentence at 20k: 38.3, 34.3, 46.7% (mean 39.8). Gap 31.5 points with seeds as the unit.
- 18 tasks: 50k 57/900, 6.3% [5, 8]; 100k 83/850, 9.8% [8, 12] (17 tasks scored; OpenCabinet pending). DEM sentence at the same steps: 37.0% and 40.8%. Training continues to 300k.
- Check before using: DP learning curves rise (0 at 5k, 2 to 3 of 150 at 10k, 10 to 13 at 15k, 24 to 25 of 300 at 20k), so it learns, slowly. 20k at batch 64 is short for DP from scratch (ResNet-18 from scratch); the paper must state the matched budget.

### Test-time-label runs (fsc_*) and depth noise
- fsc_points_2d (labels defined as at test time), 20k, seed 0: drawer 51/100, pick-place 9/100, microwave 27/100; 87/300, 29.0% [24, 34]. Seeds 1 and 2 at 15k: 37/150 and 55/150. At 15k the three seeds pool to 134/450 (29.8%) against 207/450 (46.0%) for the old-label points_2d at 15k. **A 16-point drop, over the 15-point surprise line: not trusted until checked.** Point-error sweep on fsc s0 is flat (0 to 5 cm: 40 to 43 of 150).
- fsc_points_2d_p2 (P-2 drawing arm), 5k only: 25/150. Too early.
- **fsc_points_3d_dn_d435: 1/300; fsc_points_3d_dist_dn_d435: 0/300 at 20k, and 0 at every step and every sweep mode.** Exactly zero: a pipeline fault until shown otherwise. Training loss fell normally (0.94 to about 0.32 by 20k, log train_fsc_points_3d_dn_d435_34977510.out), so the fault is likely at evaluation (depth noise or point map at eval, or normalization). The clean fsc_points_3d and fsc_points_3d_dist runs (training now) will separate noise from pipeline. Not built on.

### Name-dropout runs on old labels (fs_mse_points_2d_namedrop, fs_mse_points_3d_rgb_namedrop; 1 seed, 20k)
| Mode (150 episodes, 3 tasks) | points_2d namedrop | points_3d_rgb namedrop |
|---|---|---|
| perfect | 75 | 89 |
| name dropped | 77 | 78 |
| point dropped | 46 | 87 |
| no command | 43 | 77 |
| point on a cross-class distractor | 75 (gripper at distractor 0/50) | 89 (0/50) |
- points_2d with name dropout no longer needs the name, and losing the point costs 29 of 150, so the point now carries information. It still does not follow a cross-class distractor point (0 of 50), unlike the twin-trained and split-v2 nd30 checkpoints.
- points_3d_rgb namedrop ignores its 3D point (point dropped 87 vs 89; 40 cm error 85) and works without any command (77): it acts from the scene alone.
- No-command control, stock 20k checkpoints, 3 seeds: sentence 8/450 (1.8%) against 189/450 with the command; points_2d 81/450 (18.0%) against 221/450; points_3d s1 6/150. Every format loses well over 15 points without its command, which the Dec 13 number requires.

### 18-task rows (one seed)
- fs_mse_points_2d_all18 at 250k: 422/900, 46.9% [44, 50]. fs_mse_kv_text_all18 at 250k: 321/900, 35.7% [33, 39]. Sentence at 250k: 448/900, 49.8% [47, 53]. 300k scores are still running (kv_text: 2 of 18 tasks in).
- So on 18 tasks the structured text is 14 points below the sentence and the drawn points 3 points below, one seed each. On the 3 smoke tasks the order was the reverse. Seeds 1 and 2 of the 18-task sentence run are queued.

### Composite, policy alone (composite_policy_alone_v3; PrepareCoffee, 18-task sentence policy 300k, scripted subtask sentences, 20 demo scenes)
- 0/20 [0, 16]. The progress checks (lifted, placed, pressed) pass the replay test: 3 of 3 demos score lifted=1 placed=1 pressed=1 (job 34983540). In all 20 episodes the mug is never lifted from the cabinet, so every chain breaks in segment 1 (a cabinet pick, not in training).

### HexaShell three-way comparison on William's 7 OpenDrawer seeds (pretrain split, seeds 1000-1006)
| Condition | Success | Mean wall s | Mean replies | Mean input / output tokens |
|---|---|---|---|---|
| (a) agent alone (William, docs/hexashell_baseline.md on origin/cursor/hexashell-baseline-6294) | 0/7 [0, 35] | not readable (his records are in /home/wpg7) | 23 to 40 | not readable |
| (b) policy alone, all18 sentence 300k | 2/7 [8, 64] (seeds 1002, 1004); 7/30 [12, 41] on all 3 tasks | 81.2 | 0 | 0 |
| (c) agent plus policy, same checkpoint, prompt v2 | 0/7 [0, 35] | 934.6 | 35.0 | 710,583 / 101,569 |
- run_skill was called in 3 of 7 episodes (1000, 1001, 1003), each once, at steps 227, 600 and 287 of 750, with 400, 140 and 400 steps of policy time. Policy alone succeeds on 1002 and 1004, where (c) never called run_skill. Failure analysis: docs/system_benchmark.md, "Our 7 agent-plus-policy episodes".
- Correction to the Nov 28 18:13 entry: on seed 1000 (prompt v2) run_skill started at step 227, not about 350 (the cell output reads 400 steps run, 123 left).

## Nov 29, 03:54. MeanFlow ladder on Xiatao's recipe: launched (predictions written before any result)
- **R0** (exists): mf_ddp4_bs256, MeanFlow, batch 256 (DDP 4x64), 5k steps, left + right, no warmup, cosine to 0. Final, 100 episodes per task: PickPlace 0/100, OpenDrawer 3/100, Microwave 1/100. raw_mse over 4k to 5k: mean 1.185.
- **Rungs** (one change each, batch 256 = 64 x grad-accum 4 on one GPU; settings in docs/decisions_log.md): R1 mfx_r1_warm2k (+warmup 2000, 5k); R2 mfx_r2_const (+lr held after warmup, 20k); R3 mfx_r3_shift4 (+alpha = 4 time sampler, file 47 Sec. 4); R2w mfx_r2w_leftwrist (R2 with left + wrist). One-demo overfit: mfx_of_r2, mfx_of_r3. Scored by the watcher every 5k, 50 episodes per task (100 at the final step).
- **Predictions:** R1 at 5k within 5 points of R0 on every task (warmup alone does not fix it; file 47 H6). R2 at 5k within 5 points of R1; R2 at 20k under 15% on every task. R3 beats R2 at 5k on OpenDrawer by at least 10 points and beats the mean action open-loop (file 47 H1). Overfit: R2 arm MAE about 0.09 (like overfit1_paper), R3 below 0.05.

### Sun Nov 29 03:59 Corrections from the code review (docs/code_review_nov29.md)
- **tw_sentence_spatial stock-scene scores (PickPlaceCounterToCabinet, TurnOnMicrowave, all steps, 3 seeds) are not valid:** with no twin in the scene the eval added a spatial word anyway (twin_position returned the last body). Fixed (174e281); final checkpoints rescored as *_fixed (jobs 35035446-8). Twin-scene results (twinL3, twinpoint, twinswap) and OpenDrawer are unaffected.
- **gen_v2_sentence held-out err1/err3/err5/noname/noname_err3 are reruns of the plain held-out run**, not "sentence with name dropped" (sentence eval ignores those options). Do not read them as conditions. The watcher no longer schedules them for sentence checkpoints.
- Mac-run CSVs since Nov 28 14:10 carry a stale code_commit (the sync script left a COMMIT file); success numbers unaffected. Fixed (c9081a8).

## Nov 29, 05:00. Why fsc_points_2d scores below fs_mse_points_2d: two of three seeds barely use the images (no label bug found)
Question: fsc_points_2d (points_2d trained on labels_center, the test-time point definition) scored 134/450 at 15k against 207/450 for fs_mse_points_2d (hindsight labels). Run on Bouchet CPU (day): relabel_check 35035894, open-loop jobs 35035895-900 and 35036207-09. Scripts: policy/relabel_check.py, policy/openloop_labels.py. Images: docs/img/relabel_check/.

**Checks that passed (no bug):**
- Configs (config.json, args.txt): identical except labels_dir and code commit (d0bc82c vs b180b55-dirty). Same cams (left, wrist), mark radius 4, marks on left only, 2 cm point noise, quantiles, episodes json, norm_stats.json byte-identical, 108 instructions. The training-code diff since Nov 27 adds options whose defaults leave points_2d unchanged.
- labels_center: same episodes as the hindsight labels (502, 514, 543); the merged file equals its 6 part files; kv_text unchanged (497/502 pick-place texts equal the perfect-command text; the other 5 read "jug wide opening" in training and "jug" at test, a small mismatch shared by both label sets). CommandDataset reads labels_dir as given; the training jobs pass labels_center.
- Eval's perfect command on demo scenes equals the labels_center points: 13 demos (6 drawer, 6 pick-place, 1 microwave), largest difference 0.0005 cm, same text.
- Demo-path check (150 demos per task, gripper position from the state vector): the gripper passes within 1.9 cm (drawer), 1.9 cm (pick-place grasp) and 1.4 cm (microwave) of the new points, median. So the new points are right. The old microwave points (gripper-close position) are on the path by construction but 19.7 cm median from the button, as found on Nov 28.

**Label facts that matter, but are not the cause:**
- The pick-place place point (cabinet interior centre) is 38.5 cm median from anywhere the demo gripper goes, and it projects about 40 px above the top of the left image in every checked frame (in frame 0% of frames). So in fsc training, and in every points_2d evaluation of either checkpoint, the place dot is never drawn on the left camera. The hindsight place point is in frame 97% of frames. Fraction of frames with the dot in the left image: drawer 0.91 old / 0.93 new; microwave 0.74 / 0.93; pick-place grasp 0.97 / 0.97.

**The cause: an under-trained visual path in seeds 0 and 1.** Open-loop arm error (mean abs over the 8 executed steps, raw units, 150 training frames per task, 15k checkpoints), with the dot drawn from the hindsight labels / labels_center / no dot:
| Checkpoint | Drawer | Pick-place | Microwave |
|---|---|---|---|
| fs_mse s0 | .084 / .084 / .095 | .077 / .080 / .085 | .078 / .081 / .081 |
| fs_mse s1 | .080 / .080 / .080 | .073 / .077 / .077 | .077 / .077 / .077 |
| fs_mse s2 | .086 / .086 / .114 | .079 / .079 / .084 | .082 / .081 / .081 |
| fsc s0 | .102 / .102 / .101 | .092 / .092 / .092 | .106 / .106 / .106 |
| fsc s1 | .104 / .104 / .104 | .088 / .088 / .088 | .090 / .090 / .090 |
| fsc s2 | .076 / .075 / .090 | .071 / .069 / .079 | .073 / .071 / .071 |
- fsc s0 and s1 give the same error with the dot, with the dot moved and with no dot (to 3 decimals): they ignore it. Their error is higher than every old-label checkpoint even without a dot. Images on drawer frames, real / black / another frame's images: fsc s0 .102 / .126 / .118; fs_mse s0 .084 / .186 / .203; fsc s2 .076 / .356 / .205. fsc s0 leans little on vision at all.
- Training loss agrees. Mean loss over steps 15k to 20k: fsc s0 0.257, s1 0.235, s2 0.132; fs_mse 0.162, 0.147, 0.172; fs_mse_kv_text (no dot) 0.159, 0.167, 0.145. fsc s0 and s1 are slower from step 1k on (0.77 and 0.79 at 1k to 2k against 0.58 for fs_mse s0), smooth, with no spike or NaN. Every other labels_center points_2d run fits normally: gen_v2_nd0 0.119; tw_points_2d 0.159, 0.205, 0.161. Those use the P-2 drawing (radius 11, marks on every camera).
- Success follows the fit. fsc s2 at 15k scores 55/150, inside the old-label range (55 to 84). s0 and s1 score 42 and 37. Per task at 15k, 3 seeds pooled, fsc vs fs_mse: drawer 61 vs 92, pick-place 27 vs 38, microwave 46 vs 77 of 150. Every task drops, not only the microwave, which points to a fit problem rather than a label problem on one task. In closed loop, the gripper's closest approach to the commanded point (median) is 5.2 / 5.3 / 3.7 cm for fsc against 2.9 / 4.5 / 2.5 cm for fs_mse.
- Why only these runs: not settled. Likely explanation: the hindsight dot sits exactly on the demo's path, and on pick-place it also marks the release, so it is an easy early cue that pulls the vision path into use. The center dot is weaker: the place dot is never drawn, and the microwave dot sits at the image edge. With the small left-only mark, 2 of 3 seeds settled into a mostly proprioception-and-text solution within the first 1k steps. Code drift (d0bc82c vs b180b55-dirty) is not ruled out, because no old-label points_2d run was trained at d0bc82c.

**Verdict:** no bug in the relabel, the label files, the dataset path or eval. The fsc_points_2d deficit comes from training: 2 of 3 seeds barely use the images and ignore the dot. It is not evidence that test-time labels hurt. Not run: any new training (GPU training was out of scope for this check).

**Affected results (do not use as "labels_center vs hindsight"):**
- fsc_points_2d and fsc_points_2d_seed1, every step and mode: the Nov 29 04:00 entry's 134/450 vs 207/450 and the 20k s0 87/300; the flat point-error sweep on fsc s0 (flat because s0 ignores the dot, not because it tolerates error); the fsc_points_2d 20k drop-point control 35035608, logged as "the floor for the pointer runs"; the reference perfect-command fsc_points_2d 20k numbers on seeds 1000-1049; the agent-wording drawer modes planned on fsc_points_2d.
- Runs queued on the same recipe carry the same risk: fsc_points_2d_textaug (small left-only mark, labels_center).
- Not affected: tw_points_2d, gen_v2_points_2d_* (P-2 drawing, normal fit) and fsc_points_2d_seed2.

**Next (for the queue owner):** (1) the decisive control: fs_mse_points_2d seed 0 retrained at the current commit with the hindsight labels, which separates code drift from labels; (2) fsc_points_2d seeds 3 and 4, to measure how often the small-mark recipe fails; (3) compare formats with the P-2 drawing (fsc_points_2d_p2 is training), which fit normally on labels_center in 6 of 6 runs; (4) add an open-loop dot check to the watcher (policy.openloop_labels with labels_center and none), flagging any point checkpoint whose error does not change without the dot; (5) decide whether the pick-place "perfect" place point should be a point the gripper can reach (the cabinet shelf near its front edge) instead of the interior centre, which is never in view and 38 cm from where demos release.

## Sun Nov 29, about 05:00. Why the depth-noise-trained point-map runs score 0: not an eval bug, a train/test depth mismatch
**Symptom.** fsc_points_3d_dn_d435 and fsc_points_3d_dist_dn_d435 (point maps from depth with the D435 noise model in training, `--depth-noise d435`) scored 1/300 and 0/300 at 20k on the 3 smoke tasks (100 episodes per task), and 0 to 2 of 50 at 5k, 10k, 15k and in every Part N sweep mode. Training loss fell normally (0.40 and 0.24 at 20k; fs_mse_points_3d 0.37). Those evaluations ran on **clean** simulator depth: `policy/eval.py` added noise only with `--depth-noise`, and the watcher never passed it.

**Check 1: are the evaluation inputs the training inputs?** `policy/pointmap_check.py` builds, for the same demo frame, the training sample (CommandDataset over the depth3 store, the run's labels) and the evaluation input (simulator set to the demo's saved state at that frame, `PolicyRunner._images`, command from simulator truth). OpenDrawer, 10 training demos x frames 0 to 120 (70 frames), noise off on both sides: mean absolute pixel difference 0.01 to 0.03 (of 255) per camera for points_3d, 0.15 to 1.3 for points_3d_dist (its distance channels use the 2 cm-jittered training point against the exact eval point), same text, state difference below 1e-7. With d435 noise on both sides the hole fractions match (left 2 to 10%, wrist 23 to 26% missing, train vs eval within 0.002). **The evaluation path reproduces the training inputs.**

**Check 2: open-loop action error on training frames** (arm deltas, first 8 steps, raw units, same 70 frames; lower is better; mean-action baseline 0.166):

| Checkpoint | Test depth | Train input | Eval input |
|---|---|---|---|
| fs_mse_points_3d (clean-trained, 41/12/18% success) | clean | 0.126 | 0.126 |
| fsc_points_2d (51/9/27%) | n/a | 0.119 | 0.119 |
| fsc_points_3d_dn_d435 | clean | 0.161 | 0.160 |
| fsc_points_3d_dn_d435 | d435 | 0.135 | 0.134 |
| fsc_points_3d_dist_dn_d435 | clean | 0.183 | 0.181 |
| fsc_points_3d_dist_dn_d435 | d435 | 0.113 | 0.113 |

On clean depth both noise-trained checkpoints are no better than predicting the mean action (0.161 and 0.183 against 0.166). With the depth noise they were trained on they fit as well as the working checkpoints (0.134, 0.113). The point-map image with D435 noise has about a quarter of the wrist pixels missing (black) at every frame; a clean image is out of distribution for these models. Base, torso and mode outputs are the same as the recorded ones (zero base motion, arm mode) on every checked frame for both models, so the failure is in the arm motion.

**Verdict.** No bug in the evaluation code. The 0% is the score of a noise-trained policy on clean depth, a distribution shift the protocol caused by scoring on clean depth only. **Fix (commit 7278943):** `policy/eval.py` now scores a checkpoint at the depth noise it was trained with unless `--depth-noise` says otherwise (`clean` forces clean); every CSV row records the level in `depth_noise`. **Affected results:** every fsc_points_3d_dn_d435 and fsc_points_3d_dist_dn_d435 number before 05:00 Nov 29 (all steps, all Part N sweep modes) was measured on clean depth and stands only as "noise-trained, clean test". The rescore is the test-time noise sweep (next entry), whose d435 level is the matched condition. Not checked: whether the clean-trained runs show the reverse drop at d435 (same sweep).

**What it changes for the real-robot track.** A point-map policy trained on one sensor's noise does not transfer to a cleaner (or different) depth source. The sweep across clean, d435, d435_x2 and zed2 measures how wide that window is; if it is narrow, training should mix noise levels (including clean) rather than use one preset.

### Sun Nov 29 05:20 Agent wording fix (b): run_skill canonicalizer, no retraining (OpenDrawer, fs_mse_points_2d 20k, old labels, 50 episodes, seeds 1000-1049)
| Name the agent wrote | as written (Nov 28) | canonicalized (--canonicalize) |
|---|---|---|
| "drawer" (training wording; err0 sweep) | 37/50 | - |
| "drawer handle" | 17/50 | 37/50 |
| "right drawer" | 21/50 | 37/50 |
| "left drawer handle" | 0/50 | 37/50 |
- The canonicalizer (policy/hexashell_tool/canon.py) maps all three onto "drawer", so the policy reads exactly its training text and the loss from wording is gone. The three canonicalized runs are identical episode by episode (determinism check); against the Nov 27 err0 run (older commit) 4 of 50 episodes differ, 2 each way.
- It uses words only: the agent's name, the task's training names (ATOMIC_SEEN) and, for pick-and-place, the scene's object category list. It keeps the agent's word when nothing scores 0.5 ("bowl" on OpenDrawer stays "bowl").
- Limit: on fixture tasks the vocabulary has one name, so this is close to "ignore the agent's word". That is the point for the structured text, but it throws away the side word; the point has to carry which drawer.
- Option on RunSkillHost(canonicalize=True) and service begin(canonicalize=True), off by default. Not yet run inside an agent episode.

### Sun Nov 29 06:05 Agent wording, sentence checkpoint (OpenDrawer, fs_mse_sentence 20k, 50 episodes, seeds 1000-1049, new --sentence-rename)
The sentence run_skill sends to_sentence(command), so the policy reads "Open the <agent's name>." with no side word unless the agent wrote one. These rows send that sentence. The side word is the same in every scene, so it is wrong in about half of them.
| Sentence the policy read | as written | canonicalized (all become "Open the drawer.") |
|---|---|---|
| episode's own instruction ("Open the left/right drawer.", Nov 28 control) | 24/50 | - |
| "Open the drawer." | 10/50 | 6/50 (a1130 node, see below) |
| "Open the drawer handle." | 4/50 | 10/50 |
| "Open the right drawer." | 7/50 | 10/50 |
| "Open the left drawer handle." | 1/50 | 10/50 |
- The sentence policy needs the side word: losing it drops 24 to 10, and a wrong one or a new noun drops it to 1 to 7. Canonicalizing gets back to 10, not to 24, because the vocabulary name has no side. For sentence checkpoints the canonicalizer should keep a side word the agent gives, and the agent prompt should ask for it. Not built yet.
- **Noise floor across nodes:** the same text "Open the drawer." gave 10/50 on four runs on a1114 nodes and 6/50 on one a1130 node. Trajectories differ by node type (CPU float math), so episodes are not reproducible across node types. Rows that differ by 4/50 or less are within this.
- Points (fs_mse_points_2d): canonicalized rows are 37/50 for all three names (entry above). With an exact point, words do not need a side.

### Sun Nov 29 05:20 Swapped twin scenes: points_2d follows the point off the demo path; sentence policies follow habit (final 20k checkpoints, 50 held-out twin scenes each, CPU)
Swapped scene (`--twin-swap`, docs/twin_data.md): the twin stands at the target's demo start pose (on the path), the true target at the twin's off-path spot. The command names the category and points at the moved true target. A habit policy goes to the twin; a point follower goes off-path to the target. went_to = the copy the gripper came closer to, if within 5 cm, else neither. Conditions: normal = twin scene, point on target (`_twinL3`); conflict = point on the twin (`_twinpoint`); swap = point on the moved target (`_twinswap`).

| Checkpoint | normal: success, T/W/N | conflict: success, T/W/N | swap: success, T/W/N |
|---|---|---|---|
| tw_sentence | 5, 20/1/29 | 9, 18/1/31 | 0, 0/19/31 |
| tw_sentence_seed1 | 9, 21/3/26 | 9, 19/4/27 | 2, 3/20/27 |
| tw_sentence_seed2 | 7, 22/1/27 | 7, 22/1/27 | 1, 1/20/29 |
| tw_sentence_spatial | 7, 19/1/30 | 9, 19/3/28 | 1, 2/16/32 |
| tw_sentence_spatial_seed1 | 11, 19/1/30 | 7, 16/1/33 | 0, 3/12/35 |
| tw_sentence_spatial_seed2 | 11, 26/3/21 | 14, 26/0/24 | 0, 1/25/24 |
| tw_points_2d | 26, 39/0/11 | 1, 2/20/28 | 6, 21/1/28 |
| tw_points_2d_seed1 | 12, 30/0/20 | 0, 3/11/36 | 2, 13/2/35 |
| tw_points_2d_seed2 | 12, 34/0/16 | 1, 2/14/34 | 4, 17/2/31 |

(all out of 50; T/W/N = went to target / twin / neither)

- **points_2d, 3 seeds pooled, swap:** went to the commanded (moved) target 51/150 = 34% [27, 42], to the on-path twin 5/150 = 3% [1, 8]. Of the episodes that reached a copy, 51/56 = 91% [81, 96] went to the commanded one. Conflict (point on the off-path twin): twin 45/150 = 30% [23, 38], target 7; of those that reached a copy, 45/52 = 87%. So points_2d goes where the point is in both directions, on and off the demo path.
- **Sentence and sentence_spatial, 6 checkpoints pooled, swap:** target 10/300 = 3% [2, 6], twin 112/300 = 37% [32, 43]. In normal scenes the same checkpoints reach the target 127/300 and the twin 10/300. The 19 to 1 "preference" for the target on Nov 28 was the demo path, not the object: swap the positions and it flips to 1 to 11. The spatial word ("the left one") does not rescue it (6/150 target, 53/150 twin in swap).
- Success in swap is low for every format (points_2d 12/150 = 8% [5, 13]; sentences 4/300) and below normal (points_2d 50/150): going off-path costs grasp and place success. "Neither" stays at about half for all formats in all conditions. The twin was moved more than 2 cm in 22 to 29 of 50 swap episodes for sentence checkpoints (they grab it) and 3 to 6 for points_2d.
- Gate 1 reading (point followed in >= 50% of twin conflicts): counted over all episodes, points_2d is at 30% (conflict) and 34% (swap), below 50%, because about half the episodes reach neither copy. Counted over episodes that reach a copy, 87% and 91%. The gate's wording (all episodes or episodes that reach a copy) decides pass or fail; it belongs with the final-claim question.
- Checks: frame-0 checks on all 50 swapped scenes (0 contacts; moved target >= 41 left pixels; twin at the start pose 0 left pixels in 5 scenes, seen by no camera in 2). On the 45 passing scenes the picture is the same (points_2d swap target 48/135, twin 5; sentences target 7/270, twin 110). Rows written by cluster code at fa816a5-dirty and 26c4445, both containing b98ae90's swap code (rsynced 03:49). Jobs 35035467 to 35035477 (submitted by the watcher's new third twin eval); smoke 35034976.

### Sun Nov 29 05:45 P-3 linear probe: the dot is seen by every vision encoder; the points heads carry it and bend the action toward it (CPU, frozen checkpoints)
**What was run.** `policy/probe_dot.py` on fs_mse_points_2d 20k (old small mark, left camera only), fsc_points_2d_p2 at 10k and at its final 20k (P-2 mark r=11 on every camera, new labels) and fs_mse_sentence 20k (control: never saw a dot; dot drawn at test only). Frames from the 3 smoke tasks: probe-train = 150 policy-train episodes per task x 3 frames, probe-test = the 50 held-out scenes per task x 3 frames (never in policy training). One green dot drawn on the LEFT image only, at the command point or at a uniform random pixel, at radius 4 and 11; the red place dot stays fixed on pick-place. Twin frames: PickPlaceCounterToCabinetTwin, frame 0 and one frame before half the grasp frame, dot on the true target or on the identical twin (body origins); 200 train scenes, the 50 held-out twin scenes for test (490 frames). About 18k samples per checkpoint, 40 to 80 min on 8 CPUs (jobs 35036211 to 35036213, 35040903; code at 63555f5). Layers: v2 = vision stage 2 (left, pooled to 16 x 16 x 256), v3 = vision stage 3 (left, the 256 tokens the head reads), h1/h4/h8 = head state after cross-attention blocks 1, 4, 8. Probes are ridge regressions, alpha picked on held-out probe-train scenes. Results: `runs/probe_dot/*.json` on Bouchet (features cached next to them).

**(a) Dot location (random dot, held-out scenes).** A_diff = features minus the same frame's no-dot features; A_tok = one linear dot detector shared over the 16 x 16 token grid (location = best token); A = flattened ridge on raw features (needs many samples per grid cell, so it understates).

| Checkpoint | radius | v3 A_tok within 1 token | v3 A_diff R^2 | v3 A R^2 | v2 A_diff R^2 | head h8 A R^2 | head h8 A_diff R^2 |
|---|---|---|---|---|---|---|---|
| sentence (control) | 4 | 0.77 | 0.77 | 0.13 | 0.93 | 0.00 | 0.04 |
| sentence (control) | 11 | 0.99 | 0.91 | 0.56 | 0.97 | 0.00 | 0.10 |
| points_2d old mark | 4 | 1.00 | 0.95 | 0.89 | 0.98 | 0.09 | 0.23 |
| points_2d old mark | 11 | 1.00 | 0.96 | 0.93 | 0.98 | 0.13 | 0.26 |
| points_2d P-2 (10k) | 4 | 0.88 | 0.78 | 0.34 | 0.94 | 0.00 | 0.06 |
| points_2d P-2 (10k) | 11 | 1.00 | 0.97 | 0.94 | 0.98 | 0.15 | 0.32 |
| points_2d P-2 (20k) | 4 | 0.87 | 0.77 | 0.32 | 0.94 | 0.00 | 0.07 |
| points_2d P-2 (20k) | 11 | 1.00 | 0.96 | 0.91 | 0.98 | 0.17 | 0.30 |

(about 1,350 test samples per cell; h1 and h4 are close to h8. Median pixel error of the raw v3 probe at the trained radius: 24 px old, 19 px P-2, 49 px sentence at r=11.)

**(b) Which copy the dot is on (twin frames, paired: does the target-dot sample score above the twin-dot sample, 95 held-out frames).** v3 0.82 to 0.95, head h8 0.50 (sentence r4) to 0.85 (P-2 r11). **This probe is confounded:** a classifier that sees only the dot's pixel (u, v) scores 0.98, because the twin placement rule (off the demo path) puts the twin in predictable image spots. So (b) does not test binding of dot to object; it is reported only for completeness.
(c) Dot at command point vs random pixel (accuracy, 389 to 404 test frames): v3 0.66 to 0.94, pixel-only 0.75 to 0.77, head h8 0.51 to 0.70; sentence head 0.51 (r4) and 0.59 (r11).

**Output test (cond_check style; first predicted chunk, 8 executed steps).** Action change when only the dot moves, as a fraction of the action spread across frames; twin: shift of the summed end-effector motion along the target-to-twin direction when the dot moves from target to twin (mean +/- s.e., action units; the motion itself has norm about 4.6 to 5.7), and the share of frames where it moves toward the dot.

| Checkpoint | drawing | ordinary: cmd vs random dot | twin: change / spread | twin: shift toward dot | frames shifted toward dot |
|---|---|---|---|---|---|
| sentence | left, r4 | 0.06 | 0.08 | 0.08 +/- 0.01 | 67% |
| sentence | left, r11 | 0.13 | 0.15 | 0.04 +/- 0.02 | 57% |
| points_2d old | left, r4 (as trained) | 0.18 | 0.42 | 1.70 +/- 0.08 | 92% |
| points_2d old | left, r11 | 0.21 | 0.41 | 1.66 +/- 0.08 | 93% |
| points_2d P-2 10k | left only, r4 | 0.10 | 0.26 | 0.39 +/- 0.04 | 71% |
| points_2d P-2 10k | left only, r11 | 0.24 | 0.46 | 1.09 +/- 0.05 | 88% |
| points_2d P-2 10k | all cameras, r11 (as trained) | n/a | 0.89 | 2.90 +/- 0.11 | 91% |
| points_2d P-2 20k | left only, r4 | 0.13 | 0.29 | 0.35 +/- 0.04 | 68% |
| points_2d P-2 20k | left only, r11 | 0.27 | 0.43 | 0.79 +/- 0.05 | 76% |
| points_2d P-2 20k | all cameras, r11 (as trained) | n/a | 0.88 | 2.48 +/- 0.12 | 86% |

- **The dot is seen.** Its location is linearly readable from the vision tokens of every checkpoint, the sentence control included (v3 A_diff R^2 0.77 to 0.97; the right token or a neighbour in 77 to 100%). The DINOv3 encoder (fine-tuned in every run, on images without dots for the sentence) still encodes where a green disk is; seeing is not the bottleneck. Training with points makes the raw tokens carry it more cleanly (raw v3 R^2 0.89 to 0.94 vs 0.13 to 0.56 for the sentence), and the P-2 checkpoint reads its own large mark better than the small one (0.94 vs 0.34 raw), as trained.
- **The head carries it only after point training, and weakly as a linear code** (h8 A_diff R^2 0.23 to 0.32 vs 0.04 to 0.10 for the sentence). The head has no need to store pixel coordinates; the output test is the better read of use.
- **The output moves toward the dot.** Moving the dot from the target to an identical twin bends the first predicted chunk toward the twin in 92% of held-out frames for old points_2d (shift about 36% of the motion norm) and 86 to 91% for P-2 (20k and 10k) with its trained all-camera drawing (about 53 to 60%), against 57 to 67% and about 1 to 2% for the sentence control. This is the first chunk only, in twin scenes where the name fits both copies (no name-point conflict).
- **P-3 decision rule** (PROPOSALS: >= 50% point-follow: data; < 15% with probe R^2 < 0.5: fix the route; in between: head attention supervision): probe R^2 is well above 0.5 at the vision tokens for every checkpoint, so the route (P-2 visibility) is not the bottleneck. With the closed-loop numbers from the same day (non-twin-trained points_2d: 1 to 5 of 50 to a cross-class distractor; twin-trained points_2d follows the point in 87 to 91% of committed twin episodes), the reading is: the dot is seen and used when the name does not decide; when name and dot disagree, the name wins, which points at training signal (twin data, name dropout, point reliability P-4/P-5), not at visibility.
- Not run: the cross-class version of (b) and the output test (needs distractor positions, which the saved frames do not have); attention-mass and GroundFscore parts of the P-3 spec; seeds 1 and 2.

## Sun Nov 29, about 06:30. Test-time depth-noise sweep for the point-map runs
Run: `policy/slurm/noise_sweep.sh` (jobs 35034971, 35034972, 35034973; CPU, day), final 20k checkpoints, levels clean / d435 / d435_x2 / zed2 (policy/noise/depth_noise.py), 50 episodes per task (seeds 1000 to 1049), perfect commands, noise per episode seed. Only the policy's point map is noised. Success count of 50:

| Checkpoint (format, training depth) | Task | clean | d435 | d435_x2 | zed2 |
|---|---|---|---|---|---|
| fs_mse_points_3d (points_3d, clean (old labels)) | drawer | 23 | 0 | 0 | 0 |
| fs_mse_points_3d (points_3d, clean (old labels)) | pick-place | 7 | 0 | 0 | 0 |
| fs_mse_points_3d (points_3d, clean (old labels)) | microwave | 11 | 0 | 0 | 0 |
| fsc_points_3d_dn_d435 (points_3d, d435) | drawer | 1 | 34 | 33 | 18 |
| fsc_points_3d_dn_d435 (points_3d, d435) | pick-place | 0 | 2 | 1 | 2 |
| fsc_points_3d_dn_d435 (points_3d, d435) | microwave | 0 | 2 | 1 | 1 |
| fsc_points_3d_dist_dn_d435 (points_3d_dist, d435) | drawer | 0 | 36 | 37 | 1 |
| fsc_points_3d_dist_dn_d435 (points_3d_dist, d435) | pick-place | 0 | 5 | 4 | 0 |
| fsc_points_3d_dist_dn_d435 (points_3d_dist, d435) | microwave | 0 | 10 | 9 | 2 |

- **Matched noise restores the noise-trained runs.** At their training noise (d435) the drawer goes from 1 and 0 of 50 to 34 and 36 of 50; points_3d_dist at d435 (72%) is above the clean-trained points_3d on clean depth (46%; it scored 41/100 on Nov 27). One seed each; not a format claim.
- **The clean-trained run fails at every noisy level** (0 of 150 per level). The mismatch cuts both ways.
- **Disparity noise barely matters, missing pixels do.** Doubling the disparity noise (d435_x2) changes nothing (33 vs 34, 37 vs 36 drawer). ZED 2 noise, with fewer holes but more flying pixels at edges, halves points_3d (34 to 18) and removes points_3d_dist (36 to 1); the distance channels are computed from the noisy point map, so flying pixels near the command point corrupt them most.
- Pick-place and microwave stay low for every point-map run (0 to 10 of 50), as in the clean format study.
- Not run: the clean fsc reruns (training, at about 6k of 20k at 03:30; the watcher sweeps them at 20k), gauss levels, calibration error.

**Next:** fsc_points_3d_dist_dn_mix (queued, pool B; `--depth-noise mix` draws clean, d435, d435_x2 or zed2 per image) must hold its drawer score across all four levels. Possible later changes, one at a time: a validity-mask channel instead of black holes; hole filling at train and test.

## Sun Nov 29, about 06:00. Xiatao's shared DEM weights, converted and scored
Files: his public Drive folder (9 files, 1.79 GB; `docs/xiatao_weights.md`). Two trained MeanFlow heads (new100m, mmBERT-small text) on **8 RoboCasa tasks**, a vision tower distilled from pi0.5-RoboCasa-H50, a distilled mmBERT (not used by the heads), **no norm.pt**. Converted with `policy.research_ckpt --lang mmbert`, z-score stage rebuilt from our data (`scripts/xiatao_prep.py`). Open-loop: left + wrist beats right + wrist on all 3 trained tasks checked (fridge 0.101 vs 0.200), so his "agentview" is our left camera. Scored on CPU, seeds 1000+, split target (jobs 35035904 to 35035908):

| run | his 8 tasks | all 18 |
|---|---|---|
| zero test (untrained) | | 0/60 [0.0, 6.0] |
| hkd, execute 8 | 231/400 = 57.8% [52.9, 62.5] | 231/900 = 25.7% [22.9, 28.6] |
| hkd, execute 5 (his protocol) | 251/400 = 62.8% [57.9, 67.3] (his: 150/240 = 62.5%) | |
| btok, execute 5 | 250/400 = 62.5% [57.7, 67.1] (his: 134/240 = 55.8%) | |
| ours fs_mse_sentence_all18 300k | 523/800 = 65.4% [62.0, 68.6] | 921/1800 = 51.2% [48.9, 53.5] (paper 55.6%) |

- Conversion reproduces his number (62.8 vs 62.5%), so the pipeline runs a MeanFlow checkpoint correctly. Our MeanFlow failures are in training, not in inference or eval.
- 0/50 on each of the 10 tasks he did not train on: expected. Smoke: OpenDrawer 56/100, TurnOnMicrowave 52/100, PickPlaceCounterToCabinet 0/100.
- Not the paper's 18-task policy, and not better than our regression model on his own 8 tasks (57.8 vs 65.4% at execute 8). One eval seed each.

**Next:** fine-tuning from these weights (backlog 8) would need mmBERT text in our formats; low priority unless MeanFlow is needed.

## Nov 29, 06:02. Does our MeanFlow loss rank a trained model above a bad one? Yes (policy/mf_loss_probe.py)
- **Tested:** DEM's MeanFlow loss as train.py computes it (dispersive term off), on the same 256 training frames (OpenDrawer + TurnOnMicrowave, 8 batches of 32) and the same (r, t, eps) draws for every checkpoint. Also error against the true velocity eps - x at r = t by t bin (uniform t), and the one-step sample's error. Each checkpoint in its own normalized space; zero_base = error of predicting the mean. CPU jobs 35041808 to 35041814.
| checkpoint | mf_loss | raw_mse | FM err t<0.3 | 0.3-0.7 | t>0.7 | one-step err | zero_base |
|---|---|---|---|---|---|---|---|
| Xiatao hkd (62.8% on his 8 tasks) | **0.041** | 0.155 | 0.209 | 0.068 | 0.062 | **0.276** | 0.657 |
| Xiatao btok (62.5%) | 0.067 | 0.209 | 0.223 | 0.102 | 0.098 | 0.307 | 0.657 |
| run2_all18 190k (ours, 18 tasks) | 0.153 | 0.339 | 0.248 | 0.158 | 0.244 | 0.481 | 0.570 |
| run1_smoke 20k (ours) | 0.205 | 0.524 | 0.292 | 0.190 | 0.343 | 0.814 | 0.627 |
| R0 mf_ddp4_bs256 5k (ours, batch 256) | 0.205 | 0.584 | 0.291 | 0.193 | 0.352 | 1.023 | 0.627 |
| untrained (his layout, random init) | 1.572 | 1.581 | 1.623 | 1.581 | 1.570 | 1.591 | 0.586 |
- **Means:** the loss orders the models the way the simulator does (his trained heads well below ours, ours far below untrained), so the loss and its sampler are not broken as a ranking signal. The gap is specific: our models are worst at the noise end (t > 0.7: 0.34 to 0.35 vs his 0.06) and their one-step samples are worse than predicting the mean (1.02 and 0.81 vs zero_base 0.63), while his one-step error is 0.28. At mid t ours are within about 3x of his. This is what file 47's H1 predicts (our sampler rarely trains near t = 1, where one-step inference queries). Note his heads were trained on frozen tokens of a pi0.5-distilled vision tower with mmBERT-small text, 125,820 steps at batch 192 (docs/xiatao_weights.md); ours fine-tune public DINOv3 with NeoBERT. Those differences are not tested here.
- **Next:** the R3 rung (shift4 sampler) tests the noise-end gap directly; mfx_xia_hkd_r2 (600 steps of our training from his hkd weights) tests whether our training loop degrades a good model.

### Sun Nov 29 06:40 Composite tasks, gate 3: agent plus policy (Qwen3-VL-8B) vs policy alone, 4 new tasks x 20 demo scenes: 0 successes everywhere; the agent gets further on some stages
Setup. Policy: 18-task sentence checkpoint fs_mse_sentence_all18 at 300k, on CPU. Scenes: demo episodes 0 to 19 of each task's target composite set (the same 20 for every condition). Tasks chosen because every demo subtask maps onto one of the 18 trained skills: StackBowlsCabinet, KettleBoiling, WashLettuce, DeliverStraw (plus PrepareCoffee at the horizon budget). Progress checks (policy/composite.py progress(), grading only) are built from RoboCasa's labeler per-step signals and the env's own predicates; replay test (scripts/composite_progress_check.py): every replay that succeeds has all stages at 1 (StackBowls 4/5 replays succeed, KettleBoiling 3/5, WashLettuce and DeliverStraw 1/1 checked; the failing replays fail the matching stage).
- Policy alone, scripted: the demo's own subtask sentences in order, normalization from the matching atomic task. Budget "demo" = 1.5 x each demo segment; "horizon" = RoboCasa's composite horizon split by segment length (the agent's total budget).
- Agent plus policy: policy/commander/composite_agent.py. The agent sees the instruction and left, right, wrist images (512 px), picks one of the 18 skills and writes the sentence; no demo labels. Limits 15 replies, 40 s per skill, composite horizon. Model: **Qwen3-VL-8B on our vLLM server** (A40, job 35041826). Qwen3.8-Flash-Next was the plan, but Yale's hosted endpoint has returned "upstream unavailable" since about 03:45 (YCRC support closed until Mon); job ycrc_wait (35036077) probes it every 10 min and launches the same run (note flash_ycrc) when it answers.

| Task (20 scenes each) | Condition | Success | Stages reached (episodes of 20) | Wall s / ep | Robot s / ep | LLM calls / ep | Tokens in / out per ep |
|---|---|---|---|---|---|---|---|
| StackBowlsCabinet | policy alone, demo | 0/20 [0, 16] | smaller moved 3, larger moved 0, smaller in cabinet 0, larger in cabinet 0, stacked 0 | 109 | 22 | 0 | 0 |
| StackBowlsCabinet | policy alone, horizon | 0/20 [0, 16] | smaller moved 3, larger moved 2, in cabinet 0, 0, stacked 1 | 437 | 105 | 0 | 0 |
| StackBowlsCabinet | agent (8B) + policy | 0/20 [0, 16] | smaller moved 4, larger 0, **smaller in cabinet 4**, larger in cabinet 0, stacked 0 | 164 | 83 | 5.3 | 12.7k / 0.39k |
| KettleBoiling | policy alone, demo | 0/20 [0, 16] | lifted 0, on burner 0, burner on 0 | 208 | 34 | 0 | 0 |
| KettleBoiling | policy alone, horizon | 0/20 [0, 16] | lifted 3, on burner 0, burner on 0 | 317 | 75 | 0 | 0 |
| KettleBoiling | agent (8B) + policy | 0/20 [0, 16] | lifted 0, on burner 0, burner on 0 | 119 | 58 | 5.0 | 11.3k / 0.32k |
| WashLettuce | policy alone, demo | 0/20 [0, 16] | water on 0, lifted 1, under water 0, washed 0 | 185 | 32 | 0 | 0 |
| WashLettuce | policy alone, horizon | 0/20 [0, 16] | water on 1, lifted 2, under water 0, washed 0 | 472 | 82 | 0 | 0 |
| WashLettuce | agent (8B) + policy | 0/20 [0, 16] | **water on 13**, lifted 1, under water 0, washed 0 | 148 | 72 | 6.7 | 16.1k / 0.40k |
| DeliverStraw | policy alone, demo | 0/20 [0, 16] | drawer open 0, straw lifted 0, in cup 0 | 327 | 61 | 0 | 0 |
| DeliverStraw | policy alone, horizon | 0/20 [0, 16] | drawer open 0, straw lifted 0, in cup 0 | 709 | 127 | 0 | 0 |
| DeliverStraw | agent (8B) + policy | 0/20 [0, 16] | drawer open 0, straw lifted 0, in cup 0 | 156 | 73 | 7.4 | 18.7k / 0.43k |
| PrepareCoffee | policy alone, horizon | 0/20 [0, 16] | lifted 0, placed 0, pressed 1 | 339 | 90 | 0 | 0 |

Brackets: 95% Wilson interval in percent. Seconds are wall time per episode (policy on CPU, 12 to 16 episodes in parallel on one node, so not a speed measure).
- Gate 3 is **not met**: agent plus policy does not beat policy alone on success (0/80 vs 0/80 at either budget; with PrepareCoffee, policy alone is 0/100 at the demo budget and 0/20 at the horizon budget).
- Where the agent helps: it gets the faucet on in 13/20 WashLettuce scenes (policy alone 0 and 1/20) and puts the smaller bowl in the cabinet in 4/20 (policy alone 0). It chooses TurnOnSinkFaucet first and retries after a failure. These stage gains are single runs, one seed, and a lower-bar measure than success.
- DeliverStraw: the drawer never reaches -0.15 (the demos open it to about -0.45) in any condition, so the straw is never reached.
- Where it does not: the policy's pick-and-carry fails (kettle never lifted with the agent's sentences; lettuce lifted 1/20 in every condition), so no chain gets past its first pick-place. The agent cannot fix a skill that fails.
- The 8B agent says "done" while the job is unfinished in most episodes (done in 59 of 80 episodes, out of robot time in 21), so it used only 5 to 7.4 of its 15 replies. A stronger agent (Flash-Next) should at least keep trying; that run waits on the hosted endpoint.
- Not run: agent alone on composites (William's side); Flash-Next as the commander (endpoint down); seeds beyond one.
- Invalid run kept for the record: note qwen3vl8b (job 35041225, results/parts/comp_agent_qwen3vl8b_*): vLLM ran out of GPU memory because the 16 clients' MuJoCo EGL contexts shared its GPU; its rows are llm_error. The v2 run gives vLLM 60% of a 48 GB A40.
- CSVs: results/2026-11-29_policy_only_composite_pa_{demo,horizon}_<task>_s{0,5,10,15}.csv, results/2026-11-29_agent_plus_policy_composite_qwen3vl8b_v2_<task>.csv.

### Sun Nov 29 06:49 Pointing model pointer_v1 (frozen DEM DINOv3 + NeoBERT, heatmap head, 8k steps; sim ground-truth labels on split v2 training kitchens only; images and words at test)
| Held-out set | Best-camera 3D error, median | Within 10 cm | Image-blind prior, median | Scenes |
|---|---|---|---|---|
| Seen objects: drawer / pick-place / microwave | 2.0 / 3.4 / 0.6 cm | 98 / 82 / 100% | 9.2 / 13.8 / 11.3 cm | 42 / 27 / 44 |
| Seen objects, all | 1.4 cm | 95% | 12.4 cm | 113 |
| Unseen objects (split v2 val): cabinet / stove / sink | 3.5 / 2.8 / 2.6 cm | 94 / 100 / 100% | 15.0 / 12.5 / 16.9 cm | 35 / 30 / 22 |
| Unseen objects, all | 2.8 cm | 98% | 15.4 cm | 87 |
- Words as structured text (kv_text); with the object name only, unseen 2.9 cm / 93%. Qwen3-VL-8B points 10 to 16 cm off; the policy tolerates about 10 cm. Policy scoring with these points (fsc_points_2d and fs_mse_points_2d 20k, 50 eps per smoke task): jobs 35045034-5. Details in docs/pointing_model.md and $PROJ/checkpoints/pointer_v1/eval_heldout.json.

### Sun Nov 29 07:03 Rule-based commander, no LLM (control for the agent rows)
- **What:** policy/commander/rules.py. Rules turn RoboCasa's instruction into the structured command with the ATOMIC_SEEN template and the instruction's words (pick-place object, source, target from the sentence; drawer side kept for pointing, not put in the text). The point: SAM 3 text prompt on the left camera at 256 at reset ("drawer handle"/"handle"; "control panel"/"keypad" plus "button" for the microwave; the object name, else "object on counter"; "cabinet"/"upper cabinet" for the target), mask centroid moved onto the mask, lifted with depth. Selection rules and their base-frame priors were tuned on seeds 2000-2019 and frozen before the test seeds. Sentence checkpoints get the instruction verbatim; kv_text gets to_policy_text. One skill per episode with the full horizon, policy on CPU. 50 seeds (1000-1049) per smoke task, 20k checkpoints, seed 0. SAM 3 ran once over the 210 saved reset frames (gpu_devel job 35035133, 1 min 39 s); every episode's reset frame matched the saved one (mean pixel difference 0.0).
- **Pointing (grading only, test seeds):** grasp error median drawer 5.6 cm (54% within 10 cm; misses are mostly right-side drawers hidden by the arm or past the image edge), pick-place object 3.8 cm (78%), microwave start button 3.7 cm (72%). The cabinet target is 25 cm off (median): its interior is above the left camera's view. kv_text equalled the perfect command's text in 149 of 150 episodes (one pick-place object name differs).

| Checkpoint | Commander | Drawer | Pick-place | Microwave | Total |
|---|---|---|---|---|---|
| fs_mse_sentence | rules + SAM 3 | 24/50 | 13/50 | 26/50 | 63/150 |
| fs_mse_sentence | perfect (same seeds) | 24/50 | 13/50 | 25/50 | 62/150 |
| fs_mse_kv_text | rules + SAM 3 | 28/50 | 18/50 | 18/50 | 64/150 |
| fs_mse_kv_text | perfect | 27/50 | 19/50 | 21/50 | 67/150 |
| fs_mse_points_2d | rules + SAM 3 | 25/50 | 11/50 | 24/50 | 60/150 |
| fs_mse_points_2d | perfect | 37/50 | 15/50 | 32/50 | 84/150 |
| fsc_points_2d (test-time labels) | rules + SAM 3 | 19/50 | 5/50 | 15/50 | 39/150 |
| fsc_points_2d | perfect | 24/50 | 5/50 | 15/50 | 44/150 |
| fs_mse_points_2d | Qwen3-VL-8B (pilot, n=10 per task) | 0/10 | 0/10 | 6/10 | 6/30 |
| fs_mse_sentence | Qwen3-VL-8B (pilot) | 2/10 | 2/10 | 1/10 | 5/30 |

- **By pointing error (fs_mse_points_2d):** drawer 23/27 within 10 cm vs 2/23 beyond; pick-place 11/39 vs 0/11; microwave 18/36 vs 6/14. Sentence on the same split: drawer 18/27 vs 6/23 (those episodes are also the harder right-side scenes, so part of the gap is the scene, not the point).
- **Means:** the sentence and kv_text rows equal perfect commands within noise (the sentence row is a sanity check: the instruction is the training text). Points_2d drops from 84 to 60 of 150 and loses its lead over text; the loss tracks pointing error. A no-LLM commander beats the Qwen3-VL-8B pilot on every cell, because it keeps the training vocabulary and points from a mask, not from a VLM's coordinate guess. One seed, n=50 per cell; the 1-episode sentence microwave difference (26 vs 25) is rollout noise between the eval and Episode paths.
- **Not run:** points_3d formats (fs_mse/fsc points_3d), seeds 1 and 2, the right camera, a second skill after failure.

## Nov 29, 07:14. Our training loop moves Xiatao's good head the wrong way (mfx_xia_hkd_r2)
- **Tested:** 600 optimizer steps from his hkd weights on his 8 tasks at R2 settings (batch 64 x grad-accum 4 = 256, warmup 2000 so lr only reached 3e-5 head / 1.5e-5 vision, cams left + wrist, shipped quantiles, our defaults: vision fine-tuned, dispersive 0.25, logit-normal sampler), one L40S.
- **Train log:** raw_mse starts at 0.10 and stays 0.10 to 0.26 (two spikes to 0.6 and 1.3); total loss -0.80 to -0.78 (dispersive term included). No blow-up: our loss agrees with his model at the start.
- **But the model gets worse** (same probe frames and draws as above): mf_loss 0.041 to **0.063** (about his btok level), FM error at t > 0.7 0.062 to 0.093, one-step error 0.276 to 0.301; OpenDrawer open-loop arm MAE 0.089 to **0.104** (150 frames; mean action 0.159). Simulator score of this checkpoint (watcher, 8 tasks) pending.
- **Means:** even at a tiny learning rate our loop pulls a working MeanFlow head away from its optimum. Our training differs from his in at least: vision fine-tuned (his tokens were frozen), dispersive term 0.25 (his recipe unknown), and our rebuilt normalization. Queued one change each, first in the queue: mfx_xia_hkd_r2_frozen (--freeze-vision) and mfx_xia_hkd_r2_nodisp (--dispersive-weight 0). Code: train.py --init-from now honors those two flags (before, the loaded config's defaults won).

## Nov 29, 07:44. Fine-tuning the vision tower is what damages Xiatao's head (mfx_xia_hkd_r2_frozen)
- **Tested:** the same 600 steps as mfx_xia_hkd_r2 with one change, --freeze-vision (his heads were trained on frozen tokens).
| 600 steps from hkd | mf_loss | FM err t > 0.7 | one-step err | OpenDrawer open-loop MAE |
|---|---|---|---|---|
| start (hkd as shipped) | 0.041 | 0.062 | 0.276 | 0.089 |
| vision fine-tuned (our default) | 0.063 | 0.093 | 0.301 | 0.104 |
| vision frozen | **0.0415** | 0.068 | 0.285 | **0.091** |
- **Means:** with the vision tower frozen, our loop (same loss, sampler, dispersive 0.25, normalization) holds his model at its optimum; with the tower fine-tuned at lr up to 1.5e-5, it degrades within 600 steps. So our MeanFlow loss and data are compatible with a good model, and vision fine-tuning under MeanFlow is a live suspect for why our from-scratch runs fail (regression fine-tunes the same tower and works, so the interaction is specific to the generative objective). One probe, one seed, 256 frames; the dispersive-0 variant is still queued.
- **Added rung:** mfx_r2f_frozen = R2 + --freeze-vision (public DINOv3, from scratch), queued after mfx_r2_const.

### Sun Nov 29 08:05 Policy with points from the pointing model (pointer_v1; words from the perfect command; 20k checkpoints, 50 eps per task, seeds 1000-1049)
| Checkpoint | Drawer | Pick-place | Microwave | Total | Perfect commands | Rules + SAM 3 |
|---|---|---|---|---|---|---|
| fs_mse_points_2d (uses the dot) | 33 | 15 | 32 | **80/150** | 84/150 | 60/150 |
| fsc_points_2d (seed 0 ignores the dot) | 23 | 5 | 15 | 43/150 | 44/150 | 39/150 |
- Grasp-point error at test, median: drawer 2.2, pick-place 3.7, microwave 0.5 cm. The pointer recovers 80 of the 84 perfect-command successes on the checkpoint that uses the dot (rules + SAM 3: 60; Qwen3-VL-8B pilot: 6/30). fsc_points_2d is flat across point sources, as expected for a checkpoint that ignores the dot.

## Nov 29, 08:24. Dispersive term is not it (mfx_xia_hkd_r2_nodisp); first simulator number
- **No-dispersive variant** (600 steps from hkd, vision fine-tuned, --dispersive-weight 0): mf_loss 0.060, FM err t > 0.7 0.084, one-step 0.312, OpenDrawer open-loop 0.100. As degraded as the default run (0.063, 0.104), so the dispersive term does not cause the drift; freezing vision (0.0415, 0.091) does prevent it.
- **Simulator, mfx_xia_hkd_r2 (vision fine-tuned), his 8 tasks, execute 8, 100 episodes each:** 411/800 = 51.4% (Wilson 95% 47.9 to 54.9). hkd as shipped under the same protocol (50 each): 231/400 = 57.8% (52.9 to 62.5). A drop of about 6 points after 600 low-lr steps; the intervals overlap slightly. Frozen-vision scoring still running.

## Nov 29, 08:50. Agent strength: our commander driven by Qwen3-VL-8B, Qwen3-VL-32B and Qwen3.8-Flash-Next
- **Tested:** `policy/commander/open_model.py` (same prompt, up to 6 calls), 3 smoke tasks, 20 episodes each (seeds 1000-1019), checkpoints fs_mse_sentence 20k, fsc_points_2d_p2 20k (test-time labels, large mark on all cameras; final checkpoint finished 05:40 and was used), tw_points_2d 20k, plus --snap on both points checkpoints. Agents: Qwen3-VL-8B and Qwen3-VL-32B (our vLLM, bf16, JSON schema, greedy), Qwen3.8-Flash-Next through ycrc-llm (reasoning_effort high, no structured output). 900 episodes. Details and full table: docs/vlm_commander.md, "Agent strength".

| agent | sentence | p2 | p2 + snap | tw | tw + snap | grasp error median (first cmd) | within 10 cm | calls / in tok / out tok / LLM s per episode |
|---|---|---|---|---|---|---|---|---|
| perfect commands | 27/60 | 37/60 | - | 26/60 | - | 0 | - | - |
| Qwen3-VL-8B | 9/60 | 7/60 | 22/60 | 9/60 | 14/60 | 15.3 cm | 21% | 1.8 / 3.3k / 0.2k / 5.5 |
| Qwen3-VL-32B | 8/60 | 6/60 | 20/60 | 9/60 | 16/60 | 17.7 cm | 13% | 1.4 / 2.1k / 0.1k / 3.5 |
| Qwen3.8-Flash-Next | 9/60 | 14/60 | 25/60 | 14/60 | 19/60 | 14.4 cm | 27% | 1.7 / 3.0k / 0.5k / 2.9 |

- Wall time per episode 120 to 210 s (simulator and policy on CPU), against 3 to 6 s of LLM time.
- **Means (one training seed, n=60 per cell, 95% intervals about +-11 points, so most single-cell gaps are not significant):** going from 8B to 32B changes nothing; Flash-Next adds about 10 points on both points checkpoints with its own points (pooled 28/120 vs 16/120 and 15/120), all from better pick-place pointing (median 8.5 cm vs 13 to 15 cm). No agent gets within the points policy's capture radius on drawers or the microwave button. The snap lifts every agent to 30 to 37% pooled, still below perfect commands (37/60 on p2), because the snap picks the wrong part in about a third of commands. The sentence row is flat at 8 to 9 of 60 for all three: every agent says "right/left drawer handle" and the sentence policy fails the drawer (1 to 2 of 20) as in the Nov 28 wording result.
- **Not run:** a second training seed; Flash-Next with structured output or without reasoning; the pointing-model (--pointer) path with these agents.
- **Next:** agent words + pointing model (pointer_v1 gave 80/150 with perfect words) with each agent; canonicalized names (policy/hexashell_tool/canon.py) for the sentence row.

## Nov 29, 10:30. Full system: Flash-Next + canonical words + pointing model reaches perfect-command success
- **Tested:** our commander (`open_model.py`) with Qwen3.8-Flash-Next via ycrc-llm (agent-strength settings), 3 smoke tasks x 20 seeds (1000-1019), 20k checkpoints seed 0. New: `--canonicalize` (canon.py inside run_skill: names, missing source, stray direction onto the task's training words; sentence checkpoints get a RoboCasa-style sentence that keeps the agent's left/right) and, for points checkpoints, `--pointer pointer_v1` reading the canonical names. Job 35051423 (scavenge CPU), code 3d042fa, 540 episodes, 0 LLM errors. Full table: docs/vlm_commander.md, "Full system".

| checkpoint | as written | + snap | canonical words | canonical words + pointer | perfect cmds |
|---|---|---|---|---|---|
| fs_mse_sentence | 9/60 | - | **27/60** | - | 27/60 |
| fs_mse_points_2d | 14/60 | 19/60 | 31/60 | **30/60** | 32/60 (perfect words + pointer 31) |
| fsc_points_2d_p2 | 14/60 | 25/60 | 18/60 | **35/60** | 37/60 |
| tw_points_2d | 14/60 | 19/60 | 14/60 | **23/60** | 26/60 |

- Grasp error (first command, grading only): agent's own point 14 to 15 cm median; pointer 1.6 to 1.8 cm. Per episode with canonical words + pointer: 2.4 LLM calls, 4.5k input / 0.6 to 0.7k output tokens, 7 to 9 LLM seconds, 110 to 136 s wall (simulator and policy on CPU).
- **Means:** with the two run_skill-side fixes, the agent's commands are worth as much as simulator commands on every checkpoint (all within 3 of 60 of perfect; n=60, one seed). Words matter for the sentence (9 -> 27) and for fs_mse_points_2d (14 -> 31, which tolerates 10 cm point error, so the pointer adds nothing there); points matter for p2 and tw (words alone 18 and 14, with the pointer 35 and 23). The pointer beats the simulator-candidate snap on all three points checkpoints while using only images and words.
- Surprise checked: fs_mse_points_2d with Flash-Next's own points (14.5 cm median) equals perfect commands once the words are canonical. Consistent with its point-error sweep (err10cm 73/150 vs 84) and drop-point 52/150: the checkpoint uses the point loosely, and Flash-Next's drawer/microwave points land on the right fixture (drawer 10/18 successes with the first point over 10 cm). tw canonical words = as written at 14/60 is a coincidence of totals: 8 of 60 episodes flip.
- Caveat: canonicalizing pick objects uses the scene's object category list (episode metadata words, no positions), as in the Nov 28 fix (b). Not run: second seed, pointer without canonical words, the Qwen3-VL agents on this pipeline, agent alone on these seeds.

### Sun Nov 29 11:57 Relabel question settled (points_2d, 3 smoke tasks, 20k, 100 episodes per task, seeds 1000-1099)
| Run | Labels | Code | Drawer | Pick-place | Microwave | Total |
|---|---|---|---|---|---|---|
| fs_mse_points_2d | hindsight (gripper at grasp) | Nov 27 | 69 | 28 | 60 | 157/300 |
| fs_mse_points_2d_drift | hindsight | current | 63 | 29 | 52 | 144/300 |
| fsc_points_2d s0 | test-time (perfect_command) | current | 51 | 9 | 27 | 87/300 (ignores the dot) |
| fsc_points_2d s2 | test-time | current | 62 | 29 | 46 | 137/300 |
| fsc_points_2d s3 | test-time | current | 49 | 28 | 39 | 116/300 |
- Code drift: 144 vs 157, one seed each, within noise; not the cause.
- Test-time labels score below hindsight labels even on seeds that train normally (116 to 137 vs 144 to 157), mostly on the microwave (39 to 46 vs 52 to 60). Hindsight points (where the gripper actually was) look easier to learn from than object or part centres; test-time points are what an agent or pointer can give. s1's final is incomplete (pick-place 11 of 100 episodes); s4 is training. Not decided: which definition the paper's point format uses. Options: train on hindsight and accept a train/test gap, or train on test-time points with the larger mark (P-2 and the twin and gen_v2 runs use test-time labels and train normally).

### Sun Nov 29 12:07 Track A baselines: LIBERO, Diffusion Policy, 18-task seeds (helper)
**LIBERO (both suites in one model, seed 0, perfect commands for points):**
| Run | Step | libero_spatial | libero_object |
|---|---|---|---|
| libero_sentence | 60k final, 50 per task | 437/500 = 87.4 [84.2, 90.0] | 463/500 = 92.6 [90.0, 94.6] |
| libero_sentence | 20k, 20 per task | 154/200 = 77.0 | 175/200 = 87.5 |
| libero_points_2d | 20k, 20 per task | 185/200 = 92.5 [88.0, 95.4] | 187/200 = 93.5 [89.2, 96.2] |
- Means: on the suite where every scene has two identical bowls (spatial), the point beats the sentence by 15.5 at equal steps, and the whole gap is in the three tasks whose sentence names the bowl by a spatial phrase (ramekin, next to plate, wooden cabinet: 7, 13, 7 vs 16, 18, 17 of 20). Second benchmark agrees with the RoboCasa twin finding: points help where words are ambiguous. One seed each; libero_points_2d 40k/60k land automatically.
- No verified standard-suite LIBERO number for a DEM-like policy exists in related_notes.md; the closest verified result is GR00T 2's LIBERO-PRO points-vs-language 69.6 -> 85.0. Details: docs/libero.md.

**Diffusion Policy:** dp_smoke 3 seeds at 20k: 74/900 = 8.2% [6.6, 10.2]; dp_all18 300k: 230/1800 = 12.8% [11.3, 14.4] (DEM sentence seed 0: 51.2%). Checked loss curves, eval mode and center crop, 16/8 chunking, stage-1 stats and +-1 clip: no bug. Likely under-trained: about 4 epochs with from-scratch ResNets; dp_all18 sees 2.5x more samples per smoke task and scores 13% on them. Queued dp_smoke_100k (pool S), one change: 100k steps. Details: docs/diffusion_policy.md.

**Surprise, 18-task sentence seeds:** seed 1 and 2 score far below seed 0 at the same checkpoints: 50k 25.0 / 17.9 vs 37.0; 100k 19.1 / 22.8 vs 40.8 (n=900 each, intervals do not overlap). Same args, same norm stats (identical md5), same eval seeds, instruction, z0 and determinism fix in the CSVs, and the windowed training losses match to within 0.01. The gap is broad (OpenCabinet 33 vs 10/15, TurnOnMicrowave 21 vs 0/1, PickPlaceToasterToCounter 40 vs 6/5 of 50 at 100k). Differences left: rua-harness code (seed 0 trained and scored at b180b55-dirty, seeds 1/2 at d0bc82c / 26c4445, scored at 407d3a2) and the seed itself. Test running: seed 0's 100k checkpoint rescored with the current eval code on those 3 tasks (job 35069636). If it reproduces 21/40/33, eval code is ruled out and the seed-0 row is the outlier or training code changed. Until settled, the 18-task sentence row is not reported as a 3-seed mean.

**Queued (pool S):** fs_mse_points_2d_all18_seed1/2, fs_mse_kv_text_all18_seed1/2 (300k, same args as seed 0), dp_smoke_100k. fsc_points_3d_dist_dn_mix moved from B to S to start sooner.

### Sun Nov 29 12:14 Surprise: atomic-task normalization zeroes base motion in many composite subtasks
Segment stats (job 35069750) over the 16 composite tasks' subtask segments (44 subtask types, 5.56M frames), each segment normalized with the stats of the atomic task its subtask maps to: base-motion dims 0, 1, 2 dead (zero range in the atomic task, nonzero in the composite segment) in 15 / 23 / 15 subtask types (33.8 / 55.5 / 33.8% of composite frames), control-mode dim 4 in 13 types (30.2%), dim 11 in 3 types (8%). A policy normalized this way cannot output base motion or a mode switch in those subtasks at test time, whatever it learned. This applies to composite evaluation with the 18-task policy today (composite.py borrows atomic stats per subtask), and may explain part of the composite chain failures and the base-motion question (NavigateKitchen 0%). Next: per-subtask-type stats from composite segments, one change, before the composite fine-tune.

## Sun Nov 29, 12:12. Explore ideas: progress monitor fits demos well (offline only)
Idea: a small head on the frozen policy's vision features says how far along the skill is, so run_skill can stop
itself and the agent can check a step with no LLM call (litreview file 61, option T3; labels free from demos).
Setup: fs_mse_sentence 20k (3 smoke tasks), per-camera mean of the vision tokens + normalized state + task one-hot,
2-layer MLP, target frame/(length-1), every 3rd demo frame (116,592 frames), 6k steps (policy/done_head.py, job
35069748 on gpu_devel, 8 min). Validation = the 50 held-out demos per task the policy never trained on.
Result: held-out progress error 0.047 (mean absolute; 0.042 pick-place, 0.053 drawer, 0.047 microwave), and
AUROC 0.995 for telling the last 10% of a demo from the first 80%. Train error 0.015.
What this does not show: demos are all successes. Whether the head stays low in failed rollouts (the case that
matters) is the rollout test, queued (sig_fs_mse_sentence_20000, 150 episodes, logging only).

### Sun Nov 29 12:35 Base motion: why NavigateKitchen is 0%, and whether it blocks composites (More avenues item 6)
Checkpoint: fs_mse_sentence_all18 300k (cameras left + wrist), 0/100 on NavigateKitchen; every other 18-task run is 0 to 3 of 50.
- **Action conversion is correct.** Demo replay through `sim.lerobot_to_env_action`: replayed final base pose within 1 cm and 1.5 deg of the recorded one (8 demos checked). robosuite's HybridMobileBase moves the base in either mode (mode > 0 only changes the arm goal frame), so mode binarization cannot freeze the base. NavigateKitchen's stage-1 quantiles give base dims 0-2 the full [-1, 1] range and mode [-1, 1], so normalization does not squash base motion for this task.
- **Bug found, in the replay test's scoring only.** The stock replay test gave 14/20. `sim.reset_to_episode` calls `env.reset()` (samples a fresh kitchen and computes `env.target_pos` from it), then loads the demo XML without re-running `_setup_kitchen_references`. The target pose of a counter accessory (coffee machine, kettle, stand mixer) is then stale: three resets of the same demo moved it by 0.1 to 2 m. Fix: `sim.sync_navigation_target` recomputes the target from the loaded scene (NavigateKitchen only). Replay now 18/20 (the 2 misses end 0.2 m off, as recorded). Seeded resets, which the 18-task evaluation uses, build scene and target together (8/8 seeds match), so the 0/100 is not a scoring artefact.
- **What the policy does (6 seeded rollouts on the Mac, policy/nav_check.py rollout).** It commands the base (base mode on 94 to 100% of steps, base command above 0.1 on 71 to 100%) but: 3 of 6 push forward into furniture (net displacement 2 to 6 cm over 450 steps, mean forward command 0.2 to 0.6); 2 of 6 drive 3.5 to 4.4 m away from the goal; 1 reaches 0.23 m (the check needs 0.20) and drifts off. Mean absolute yaw command 0.06 to 0.28, against a demo spread of 0.49: it under-turns and drives forward.
- **Information test (policy/nav_check.py goal).** A 2-layer MLP from 5 numbers (goal base pose in the robot frame: dx, dy, sin and cos of heading error, distance) to the 3 base commands, trained on 450 demos (hindsight goal = the demo's final base pose), no images. Held-out demo MAE 0.23 to 0.26 vs 0.34 to 0.44 for the mean action. Closed loop with the goal from `env.target_pos` (an oracle command, like `commands_gt` for the other formats): **14/20 (70%, 95% interval 48 to 85%)** on seeds 1000-1019, against 0/100 for DEM. The 6 misses stall 1.9 to 3.7 m away (the controller is blind, so it can stall on furniture).
- **Means.** NavigateKitchen fails for lack of goal information, not for lack of control. The goal fixture is usually out of the left camera's view at the start, and a sentence plus absolute base position does not tell the policy where it is. Weighting the base dims would not help. The command format matters here: a goal pose in the robot frame (a pose-path or 3D-point command for the base) is the natural command for navigation, and it is the format the agent can give from its own map.
- **Composites.** `scripts/composite_base_motion.py` (5 gate composites, all demos): DeliverStraw's first subtask OpenDrawer moves the base in 100% of demo segments (median 0.47 m, 19% of frames), but OpenDrawer's atomic quantiles are constant on base dims 0-2, so under composite evaluation the policy's base output unnormalizes to exactly 0 for that subtask. Order: OpenDrawer > PickPlaceDrawerToCounter > NavigateKitchen > PickPlaceDrawerToCounter; the drawer never opened in 0/60 runs, so the chain breaks before navigation is reached. KettleBoiling, StackBowlsCabinet, WashLettuce and PrepareCoffee move the base in under 6% of segments: base motion does not explain their 0%. The 16-composite version is queued (job 35071295).
- **Not run yet:** 20-episode cluster rollout (35071259), replay over 100 demos (35071260), open-loop base error on 400 frames (35071297), all CPU, pending on Priority. Outputs land in `runs/nav_check/` and `logs/cpu_<job>.out` on Bouchet. Not tried: the goal-pose command inside DEM (a training run); per-subtask composite stats (another helper owns it).

## Nov 29, 12:37. Simulator scores of the three 600-step runs from Xiatao's hkd head (his 8 tasks, execute 8, 100 episodes each)
| run (one change each from mfx_xia_hkd_r2) | success | Wilson 95% | per task (Fridge, Toaster, Coffee, Drawer, Mixer, Dishwasher, Kettle, Microwave) |
|---|---|---|---|
| hkd as shipped (50 each) | 231/400 = 57.8% | 52.9 to 62.5 | |
| mfx_xia_hkd_r2 (vision fine-tuned, dispersive 0.25) | 411/800 = 51.4% | 47.9 to 54.8 | 63, 62, 30, 58, 62, 45, 61, 30 |
| mfx_xia_hkd_r2_nodisp (dispersive 0) | 430/800 = 53.8% | 50.3 to 57.2 | 67, 56, 29, 56, 64, 51, 62, 45 |
| mfx_xia_hkd_r2_frozen (vision frozen) | **462/800 = 57.8%** | 54.3 to 61.1 | 65, 61, 39, 59, 68, 58, 68, 44 |
- **Means:** the simulator agrees with the loss probe. Frozen vision keeps his head exactly at its shipped level (57.8% both); fine-tuning the vision tower for 600 low-lr steps costs about 6 points (462 vs 411 of 800, a two-proportion z of about 2.6); removing the dispersive term recovers part of it at most (430/800, inside the noise of both). One seed each.

## Sun Nov 29, 12:48. Explore idea 2: executing the whole 16-step chunk is free; replanning every 4 steps hurts
fs_mse_sentence and fs_mse_points_2d 20k, 3 smoke tasks, 50 episodes each (seeds 1000-1049), --execute 4/8/12/16,
CPU. Success sentence 38.0/41.3/38.7/40.0%, points_2d 45.3/57.3/52.0/55.3% (150 episodes per cell). Execute 16 vs 8
paired: 13 vs 11 and 17 vs 14 flips, no difference; model ms per robot step 63 to 22 and 54 to 22. Execute 4 vs 8 on
points_2d: 26 lost, 8 gained (sign test p = 0.003). Surprise: more closed-loop is worse, as in DEM's own ablation
(replan every step 50.6 vs 55.6). Guess at why: each new chunk from a slightly different image can switch the
mode (which approach path), and switching mid-motion wastes steps; longer commitment smooths that. Details and
table in docs/explore_ideas.md.

### Sun Nov 29 12:56 Generalization test with the pointing model (split v2 val, 35 unseen-object scenes per checkpoint, gen_v2 20k checkpoints)
| Run | Seen (100/seed) | Perfect points | Pointer | Pointer, name dropped | Full system (Flash-Next + canonical + pointer) |
|---|---|---|---|---|---|
| nd30, 3 seeds pooled | 83/300 [23, 33] | 28/105 [19, 36] | 29/105 [20, 37] | 26/105 [17, 34] | 29/105 [20, 37] |
| nd0 (no name dropout) | 29/100 | 4/35 | 7/35 | 3/35 | 6/35 |
| sentence | 20/100 | 3/35 | - | - | 6/35 |
- Unseen/seen ratio (gate 2 needs >= 0.5): nd30 perfect 0.96, pointer 1.00, pointer with the name dropped 0.90, full system 1.00 (per seed 0.79 to 1.29). nd0: 0.39 / 0.69 / 0.30 / 0.59; sentence 0.43 / full system 0.86.
- Pointer grasp error on these unseen objects: median 3.5 cm, 9/105 over 10 cm; full system (agent's canonical names to the pointer) 4.1 cm, 24/105 over 10 cm. Full system cost: 1.4 to 1.7 LLM calls, 2.0 to 2.7k input tokens per episode, 0 LLM errors.
- Reading: a small points policy trained with name dropout handles objects it never trained on as well as seen ones when a small local pointer gives the point, even with no name. One training budget (20k, 3 smoke tasks), val half only (test half locked), 35 scenes per seed: the intervals are wide.

### Sun Nov 29 13:12 Held-out 2-step chain (pick an unseen object into the cabinet, then open the nearest top drawer): design flaw, not a seam result
Step 2 alone ("valdrawer": drawer step in the same scenes, nothing before it) is 0/34 for all four gen_v2 20k checkpoints, so the drawer step cannot succeed from the pick-place base pose (no navigation; the drawer is 0.46 to 0.82 m away; OpenDrawer demos start beside the drawer). Chain success 0 everywhere is therefore not evidence about seams. Step 1 inside the chain (unseen object picked into the cabinet, 34 val scenes): nd30 seed 0 10/34, with the name dropped 7/34; seeds 1 and 2 similar (7 to 15); sentence 3/34 (3/34 name dropped); seen scenes nd30 10/33, sentence 11/33. Redesign before rerunning: choose a second step whose alone rate from that pose is at least 30% (check first), or add a navigation step once the navigation command lands (followups item 7).

## Sun Nov 29, 13:27. Explore idea 1: the progress monitor is more confident of "done" on failures than on successes
Rollouts of fs_mse_sentence 20k with the demo-trained progress head logged (94 of 150 episodes in; array
35072860). Max progress over the episode predicts failure, not success (AUROC for success 0.31 pooled, 0.06 on
the microwave); failed microwave episodes sit at 1.0, successes end near 0.9. Final-state progress separates
only on the drawer (0.81). Reading: the head learned the arm pose at the end of demos; failed presses and missed
places end in that pose, and successes end the episode before the arm retreats. As a stuck detector (no gain for
160 steps) it ties a 400-step time cap (1/44 lost, 69% vs 68% of steps). This is the most surprising result of
the explore round: held-out demo AUROC 0.995 told us nothing about rollouts. Next: train on rollout failures with
success labels from training kitchens (docs/explore_ideas.md, "What to try next").

## Nov 29, 14:00. A1d: the 18-task sentence policy alone on RoboCasa's pretrain kitchens
- **Question (PROPOSALS A1d, research agent):** how much of the 51% target-split policy-alone score survives kitchens the demos never show? Prediction written before: 15-30%.
- **What was run:** fs_mse_sentence_all18 ckpt 300k, our eval (policy/eval.py, CPU, day partition, array 35072952) with RUA_SPLIT=pretrain in policy/sim.make_env, which applies RoboCasa's own split="pretrain" arguments (obj_instance_split pretrain, layout_ids -2, style_ids -2: layouts and styles 11 to 60). 18 tasks x 50 episodes, seeds 1000-1049. Check before the run: OpenDrawer seeds 1000-1002 give layout/style (21,20), (31,55), (41,22) with the flag and (3,3), (10,10), (7,7) without; seed 1000 matches the HexaShell bench record. Every row's layout_id is in 11-60.
- **Result:** 229/900 = 25.4% [22.7, 28.4] vs 921/1800 = 51.2% on target. Per-task numbers in docs/findings.md. Biggest drops: OpenCabinet 78% to 16%, TurnOnMicrowave 51% to 6%, TurnOnSinkFaucet 75% to 28%. Smallest: OpenStandMixerHead 88% to 58%, CloseToasterOvenDoor 61% to 54%. Prediction held.
- **Bug hit:** the first array (35070200) crashed after one episode per shard: eval.py's new layout_id column (ef4a02f) held numpy int64, which broke the JSON progress line. Fixed (e11074c), resubmitted.
- **Not run:** seeds other than 1000-1049; a points or kv_text checkpoint on pretrain kitchens; which factor (layout, style, objects) costs most (another helper's RUA_SCENES runs).

## Nov 29, 13:58. Ladder, first checkpoints (5k; 50 episodes per task; R0's numbers are its final 100-episode scores)
| rung | PickPlace | OpenDrawer | Microwave | pooled | OpenDrawer open-loop MAE (random / mean action 0.159) | one-step err (zero_base 0.627) |
|---|---|---|---|---|---|---|
| R0 mf_ddp4_bs256 5k | 0/100 | 3/100 | 1/100 | 4/300 | 0.204 | 1.023 |
| R2 mfx_r2_const 5k (warmup 2000 + constant lr) | 0/50 | 0/50 | 4/50 | 4/150 | 0.176 | 0.875 |
| R2f mfx_r2f_frozen 5k (R2 + frozen public DINOv3) | 0/50 | 0/50 | 0/50 | 0/150 | 0.231 | 1.060 |
- R1 (warmup only) is not yet run, so R2 at 5k is compared with R0 here (two changes). Neither moves success off zero. Freezing the public DINOv3 tower from scratch does not help (it held Xiatao's trained head in place, but his tower is pi0.5-distilled, not public). R3 5k and the 10k to 20k checkpoints pending.

### Sun Nov 29 14:21 Navigation with a goal: classical base controller and a goal-pose command for DEM (followups item 7)
Context: DEM scores 0/100 on NavigateKitchen because the sentence carries no goal; a 5-number goal-pose net with no images reaches 14/20 (12:35 entry). Two arms, both commanded with the goal from the simulator (an oracle command, as policy/commands_gt.py gives perfect points; grading via env._check_success only).

**Classical arm (policy/nav_controller.py, behind run_skill-style `navigate(env, target=xyz | goal_pose=(x, y, yaw))`).** Odometry = the robot's own base pose from the state vector. Three things the first version got wrong, found on dev seeds 1000-1019 on the Mac:
- The base has a deadband: base commands below about 0.3 barely move it (measured: about 0.2 to 0.3 forward and sideways for 100 steps moved 2.5 cm). A plain P-controller crawls once within about 15 cm of a waypoint. Fix: a speed floor of 0.5 (yaw 0.3) outside a 4 cm tolerance.
- Without a map the straight line runs into the island or the fixture the robot starts at. Added A* on a 5 cm occupancy grid built from fixture footprints (exterior sites, or position + size + yaw for boxes and panel cabinets; fixtures whose bottom is above 1 m, such as wall cabinets, do not block), inflated 0.55 m. The map comes from the simulator's model: a stand-in for a SLAM map, no object or goal information.
- The base's collision box (0.7 x 0.5 m) is centred 0.2 m behind the base origin; planning for the origin let the rear clip the island. The planner now plans for the footprint centre, and the robot first backs straight out 0.3 m (as the demos do).

| NavigateKitchen, 100 episodes each | seeds 1000-1099 | held-out seeds 2000-2099 | median steps (successes) |
|---|---|---|---|
| DEM sentence, fs_mse_sentence_all18 300k (earlier) | 0/100 | | |
| goal-pose net, 5 numbers, no images (earlier, 20 eps) | 14/20 | | |
| P-controller, goal pose, no map | 82/100 [73, 88] | 78/100 [69, 85] | 73 |
| P-controller + A* map, goal pose | **100/100 [96, 100]** | **100/100 [96, 100]** | 95 |
| P-controller + A* map, point only (0.6 m ahead of the goal pose; heading = facing the point from the arrival direction) | 13/100 | | 63 |
Intervals Wilson 95%. Successes end just inside the check (0.19-0.20 m, cos 0.980-1.0) because the controller stops on the success signal, as run_skill does. The plain controller's misses stall 0.7 to 2.4 m away against furniture. The point-only misses end 0.17 to 0.23 m from the goal with the wrong heading: a point does not fix which way to face, and the check needs heading within 11 deg. Tuning used seeds 1000-1019; the held-out seeds 2000-2099 give the same 100/100.

**Inside a composite (policy/nav_segment.py, DeliverStraw, demo episodes 0-49).** Restore the demo's simulator state at the first frame of its NavigateKitchen segment ("navigate to the cup on the dining counter", straw in hand), run one navigation method for up to 1.5 x the demo's segment length, then the remaining subtask ("place the straw in the glass cup") with the sentence policy. Reached = base within 0.2 m and cos >= 0.98 of the demo's end-of-segment pose.
| navigation method | reached | composite success | notes |
|---|---|---|---|
| demo's recorded actions (replay) | 49/50 | 0/50 | the hand-off restore is sound |
| DEM sentence policy | 0/50 | 0/50 | ends 1.4 to 2.7 m off, often facing away (cos down to -0.99) |
| controller + A* map, demo end pose (oracle pose) | 30/50 | 0/50 | 9 misses stop 0.24 to 0.6 m short at the time limit, 11 blocked 1 to 4.6 m off |
| controller + A* map, glass cup position (oracle point), standoff 0.45 m | 0/50 | 0/50 | ends 1.0 to 1.5 m off with heading error about 180 deg: on the wrong side of the dining counter |
- The place step fails after every method, even after the demo's own navigation (0/50): the sentence policy cannot put the straw in the cup from there. So composite success cannot show a navigation gain on DeliverStraw yet; "reached" is the measure.
- A pointed 3D target is not enough for navigation: it fixes where, not from which side. The command needs an approach direction (the side the agent sees free floor on, or a surface normal from depth), or the goal pose itself.
- 21 of 50 controller runs end with the straw not moved from where navigation started (labeler "lifted=0"), against 3 of 50 in replay: the straw may slip while the base drives; not checked further.

**Learned arm (format sentence_goal; policy/variants.py GoalDataset, PointDEM).** The stock sentence plus one token: goal base pose in the current robot frame (dx, dy, sin and cos of the heading error, distance) through the same Fourier + MLP encoder as the point tokens. Training goal = the demo's final base pose (2 cm and 3 deg noise); test goal = env.target_pos / target_ori (eval.py) or command["goal_world"] (run_skill). Only NavigateKitchen carries a goal; the token is masked for the other 17 tasks, so their conditioning is exactly the sentence model's (unit test: a masked token leaves the output unchanged). Smoke tests: 3-step fine-tune from fs_mse_sentence_all18 300k on Bouchet (format saved, encoder fresh), eval path and nav_segment --nav goal on that checkpoint (job 35081077). The 30k fine-tune `nav_goal_all18` (all 18 tasks, init from 300k, mse, left + wrist) is queued in pool S; **not trained yet**: all 8 scavenge GPU jobs are pending (ReqNodeNotAvail), and the pool's cap counts pending jobs. The watcher will score the final checkpoint on all 18 tasks, 100 episodes each (NavigateKitchen and the regression check).

**Composite agent.** `policy/commander/composite_agent.py --nav-controller 0.45` sends the agent's NavigateKitchen calls to the planned controller (target: the pointer's 3D point for the agent's target name with --pointer, else the task's navigation object, logged as oracle). Not run with the LLM: in the 20 DeliverStraw agent episodes so far the drawer never opens, so navigation is never reached, and the segment test above shows that even with navigation done the place step fails.

**Means.** Navigation is solved by a goal pose plus a map, not by the policy: a classical controller does 100/100 with the oracle pose. What the agent must supply is a pose (or a point plus an approach side), not a point alone (13/100, and 0/50 on DeliverStraw). For composites, DeliverStraw is limited by the drawer and by the final place, not by navigation.
**Not run:** the sentence_goal training and its scores; controller with the agent's own pointed target (needs the pointer to name a fixture or counter side); the composite agent with --nav-controller.

## Nov 29, 15:00. Hand-off: the policy starting from mid-task and perturbed states
- **Question:** in the system the agent hands the arm to run_skill wherever it left it. Does the policy cope with starts that are not a clean task start? DEM has no history input (one frame, the 16-number state, the sentence), and training samples every demo frame with the full-task sentence, so a mid-task start on the demo path is in distribution by construction. An arm moved off the path is not.
- **Method** (`policy/handoff.py`, batch `policy/slurm/handoff_array.sbatch`): restore a held-out demo's saved simulator state (extras states.npz) at 0, 25, 50 or 75% of the demo (arm, gripper and objects as the demo had them; at 50% the gripper holds the object in pick tasks); for `pert` conditions, then drive the gripper 5 to 20 cm in a random direction (unit-vector z >= -0.3) with the arm controller, gripper command held (achieved offset median 12.5 cm, residual 0.6 cm); for `agent`, drive the arm to where HexaShell's agent left it before a run_skill call (9 real hand-offs from `HexaShell_bench/results/agent_plus_policy_pretrain`, arm 0.1 to 72 cm and 0.5 to 152 deg from its start pose; the agent's base moves, up to 59 cm, are not reproduced; the agent's runs store tcp, rotation, width and base per step, not the full simulator state). The policy then runs for the task horizon minus the demo frames already used. Seeds 1000+i, one rollout per demo per condition, the same demos across conditions (paired).
- **Tests before trust.** Replay test from the restore point (demo's own actions): smoke tasks 29/30 at each of 25/50/75% (the one failure is demo 467, which fails at every fraction); Mac 27/27. On the 18 tasks at 50%: 14 tasks replay as well as from the start, but CoffeeSetupMug 3/10 (start 9/10), PickPlaceDrawerToCounter 5/10 (10/10), PickPlaceToasterToCounter 3/10 (8/10) and CloseBlenderLid 0/10 (3/10) do not, all with the object in the gripper: restoring a mid-grasp state loses something in those tasks (not found yet). Their mid50 and pert50 numbers are left out of the "replay-valid" rows below.

**Smoke tasks, fs_mse_sentence 20k, 50 held-out demos per task (150 per condition)**

| condition | PickPlace | OpenDrawer | Microwave | all 3, % [95% CI] |
|---|---|---|---|---|
| start (demo frame 0) | 13/50 | 34/50 | 25/50 | 72/150 = 48.0 [40, 56] |
| mid25 | 23/50 | 22/50 | 26/50 | 71/150 = 47.3 [40, 55] |
| mid50 | 32/50 | 26/50 | 34/50 | 92/150 = 61.3 [53, 69] |
| mid75 | 48/50 | 45/50 | 42/50 | 135/150 = 90.0 [84, 94] |
| pert0 (start, arm moved 5-20 cm) | 10/50 | 17/50 | 14/50 | 41/150 = 27.3 [21, 35] |
| pert50 (mid50, arm moved 5-20 cm) | 30/50 | 14/50 | 4/50 | 48/150 = 32.0 [25, 40] |
| agent (arm where HexaShell's agent left it) | 6/50 | 17/50 | 2/50 | 25/150 = 16.7 [12, 23] |

Paired on the same demos and seeds: start to pert0 loses 41 and gains 10 episodes (McNemar p = 1.5e-5); mid50 to pert50 loses 52, gains 8 (p = 5e-9); start to agent loses 48, gains 1 (p = 2e-13); start to mid25 loses 27, gains 26 (no change).

**18 tasks, fs_mse_sentence_all18 300k, last 25 demos per task.** These demos are training scenes (the run used all demos), so absolute rates are optimistic; the comparison between conditions is what counts. CloseBlenderLid at 96 of 100 episodes when written (start 2/25, mid50 0/25, pert0 0/25, pert50 1/21).

| condition | 17 tasks (all but CloseBlenderLid) | 14 replay-valid tasks |
|---|---|---|
| start | 271/425 = 63.8 [59, 68] | 224/350 = 64.0 [59, 69] |
| mid50 | 305/425 = 71.8 [67, 76] | 269/350 = 76.9 [72, 81] |
| pert0 | 203/425 = 47.8 [43, 53] | 172/350 = 49.1 [44, 54] |
| pert50 | 217/423 = 51.3 [47, 56] | 195/349 = 55.9 [51, 61] |

Paired: start to pert0 loses 105, gains 37 (p = 1e-8); mid50 to pert50 loses 104, gains 18 (p = 7e-16). Largest pert0 drops: OpenStandMixerHead 23 to 10 of 25, TurnOnMicrowave 11 to 3, CloseToasterOvenDoor 19 to 11, PickPlaceCounterToCabinet 17 to 9. Drawer, cabinet, kettle and faucet barely move (22 to 22, 22 to 22, 18 to 17, 21 to 20).

- **Offset size (smoke):** pert0 success 38% under 8 cm (6/16), 28% at 8 to 12, 26% at 12 to 16, 23% at 16 to 25 cm; pert50 40, 30, 33, 29%. Even small moves cost most of the drop.
- **Agent hand-offs:** the two PickPlace hand-offs that barely moved the arm (0.1 and 1 cm) score 6/33, close to start (13/50); the 32 cm, 40 deg one scores 0/17. Microwave hand-offs with 78 to 152 deg of wrist rotation score 2/50. OpenDrawer hand-offs (6 to 17.5 cm, 13 to 43 deg) score 17/50 against 34/50 from the clean start.
- **Means:** (1) No mid-task gap on the demo path: the policy picks up a task part way through, object in hand or not, as well as or better than from the start (mid25 = start; mid50 and mid75 higher because less is left to do). The sentence assuming a clean start does not hurt. (2) A real gap off the path: moving the arm 5 to 20 cm costs 20 to 30 points on the smoke tasks and 14 to 21 on 18 tasks, and the agent's real hand-off poses (with large wrist rotations) cost 31 points on the smoke tasks. In the system, the agent should hand over with the arm near a demo-like pose (for example `robot.home()` before run_skill, or no manual moves before a skill), not where its own reaching left it. (3) Training fix under test: state-input noise (8 cm on the gripper position, half the samples; images and actions unchanged), queued as `S | fs_mse_sentence_sn8`. Demos give no recovery actions, so this can only teach the policy to rely less on the state input; it cannot teach it to come back from an off-path image.
- **Not run:** the state-noise checkpoint's score (training waits for a scavenge GPU); hand-off with the agent's base moves; a home-before-skill rule inside HexaShell; the cause of the mid-grasp restore failures in 4 tasks.
- Files: results/2026-11-29_handoff_*.csv (code 772f896e and 5a4079b3; runs 35076057, 35076830, replay 35070211 and 35081530), runs/handoff_agent_offsets.json on Bouchet.

### Sun Nov 29 14:55 Composite normalization fix: per-subtask-type statistics from the composite segments (followups item 1)
Change (decisions_log 14:45): `--composite-seg-stats` gives each composite subtask type (keyed by the demo's subtask name, 27 names over the 16 composites) its own stage-1 q01/q99, computed over the composite segments of episodes 20 onward; stage 2 stays the init checkpoint's z-score. Saved in norm_stats.json `segment_stats`. policy/composite.py uses the same key; the agent paths (composite_agent, robust_agent composite episodes) use the agent's skill name (per_subtask, then pooled per_skill). Checkpoints without `segment_stats` fall back to atomic_for as before; `--seg-stats FILE` / RUA_SEG_STATS adds them to an old checkpoint at eval only.
- **Smoke 1 (job 35082190, 200 steps, gpu_devel): a second bug.** Plain q01/q99 per segment type left dims that are zero in most frames with a tiny nonzero range: PickPlaceCounterToStove base x has q01..q99 = 0.01, so its rare base moves normalized to 155. Loss jumped to 3.8 and 3.2 on single batches. Fix: any dim whose q01..q99 range is under 0.1 x its min..max range uses min/max (unit tests for both the dead and the sparse case).
- **Smoke 2 (job 35083179):** loss 0.73 -> 0.26 over 200 steps, no spikes; one scripted DeliverStraw episode used `per_subtask:<name>` statistics on all 4 segments.
- **Coverage (job 35083180, `scripts/composite_seg_stats.py --write`, runs/segstats_all16.json):** subtask types (of 44 composite x name pairs) with a dead base (0-2) or mode (4) action dim: 25 under atomic statistics (59% of composite frames), **0** under segment statistics. Largest stage-1 action value under segment statistics 8.5 (StirVegetables PickUpSpatula); dims still constant are those that never move in that subtask (e.g. base in TurnOnMicrowave).
- Running: eval-only scoring of the old 18-task checkpoint (fs_mse_sentence_all18 300k) on the 5 gate composites with these statistics (arrays 35083843 demo budget, 35083844 horizon, 20 demos each); the fine-tune `compft_sentence_all18_60k_segstats` is queued in pool S.

## Nov 29, 15:00. Policy-led hand-off: can the policy tell the agent it is stuck or unsure?
- **Question** (STANDING_ORDERS "More avenues" 2): instead of the agent choosing how long a skill runs, the policy stops and hands back when it is unsure or stuck. Needs a signal, available at run time with no simulator truth, that predicts failure early.
- **Code:** `policy/unsure.py` (log, analyze, loop, summary), `run_skill(stop_check=...)` (stops with reason "stuck", "unsure" or "time"), `policy/slurm/unsure_array.sbatch`, `unsure_loop_array.sbatch`. No training. Another helper logs overlap disagreement and stall through `eval --log-signals` on the 20k smoke checkpoints (docs/explore_ideas.md); this run adds the ensemble and sample-spread signals, other checkpoints, the time-matched AUC and the loop.
- **Signals, per action chunk** (predict 16, execute 8), in the policy's normalized action units: `dis` RMS between the 8 actions the previous chunk planned but did not run and the new chunk's first 8; `ens` RMS between this chunk's first 8 and the mean of two other seeds of the same recipe on the same observation; `svar` spread over 4 extra noise draws (MeanFlow only: the MSE checkpoints are deterministic, and the flow-matching ones score 0/150); `stall` minus how far the hand moved over the last 40 or 80 steps. `_cum` is the running mean from the call's start; the plain names average the last 40 steps.
- **Runs (CPU, seeds 1000-1049, 50 per task):** sent18 = fs_mse_sentence_all18 300k (members: _seed1 150k, _seed2 125k; the only later seed checkpoints), 84/150; p2 = fs_mse_points_2d 20k (members _seed1, _seed2 20k), 84/150, the same 37/15/32 as the Nov 27 eval of this checkpoint on these seeds (the log loop reproduces eval); mf = mfx_xia_hkd_r2 600 (MeanFlow) on 4 of its tasks, 101/200. Logging costs about 25% of wall time with two ensemble members.
- **AUC for final failure among episodes still running at step t** (successes drop out as they finish, so later columns have fewer successes; per task, then mean over tasks):

| run | signal | t=96 | t=200 | per task at t=96 |
|---|---|---|---|---|
| sent18 | ens_cum | 0.63 | 0.67 | drawer 0.77, pick-place 0.63, microwave 0.50 |
| sent18 | dis_cum | 0.56 | 0.58 | 0.57, 0.58, 0.53 |
| sent18 | stall40 | 0.61 | 0.51 | 0.68, 0.51, 0.66 |
| p2 | ens_cum | 0.74 | 0.79 | drawer 0.77, pick-place 0.81, microwave 0.63 |
| p2 | dis_cum | 0.64 | 0.46 | 0.77, 0.64, 0.53 |
| p2 | stall40 | 0.50 | 0.55 | 0.62, 0.53, 0.35 |
| mf | svar_cum | 0.58 | 0.59 | fridge 0.71, mug 0.61, drawer 0.45, microwave 0.55 |
| mf | dis_cum | 0.60 | 0.56 | 0.70, 0.60, 0.44, 0.64 |
| mf | stall80 | 0.43 | 0.41 | 0.47, 0.56, 0.44, 0.28 |

- **Offline hand-back rule** (threshold per task set on even seeds, scored on odd seeds and back; at most 10% of calibration successes cut; summed over tasks): the share of failed-episode robot steps saved, against a plain step cap chosen the same way.

| run | ens_cum | dis_cum | stall80 | svar_cum | step cap | ens or cap |
|---|---|---|---|---|---|---|
| sent18: saved / failures fired / successes cut | 48% / 47 of 66 / 13 of 84 | 21% / 22 / 13 | 24% / 30 / 11 | - | 40% / 66 / 10 | 45% / 55 / 11 |
| p2 | 41% / 42 / 11 | 24% / 23 / 8 | 22% / 28 / 16 | - | 49% / 66 / 12 | 60% / 66 / 17 |
| mf | - | 21% / 31 / 12 | 17% / 28 / 14 | 22% / 34 / 10 | 43% / 99 / 11 | - |

- **Loop, new seeds 1050-1099** (thresholds from the runs above; equal total budget = the task horizon; 150 episodes per row). Conditions: `fixed` one call for the horizon (today's single call); `stop` the caller ends the episode at the first hand-back; `home` open the gripper, drive the hand to its start pose, same command again (at most 2 hand-backs); `lift` the same after backing 8 cm up and 5 cm back; `agent` Qwen3.8-Flash-Next (ycrc-llm, free, reasoning high) reads the policy's report (reason, time used, hand motion, finger opening) and the left and right images, then picks retry here / home / back off / stop. Hand-back on `ens_cum` or on a fixed time slice (`cap`, the per-task cap above).

| policy | condition | hand-back on | success | robot s per episode | successes per robot minute | LLM calls / s per episode |
|---|---|---|---|---|---|---|
| sent18 | fixed | - | 85/150 | 21.4 | 1.59 | 0 |
| sent18 | stop | cap | 74/150 | 15.6 | 1.89 | 0 |
| sent18 | stop | ens_cum | 61/150 | 13.0 | 1.87 | 0 |
| sent18 | home | cap | 79/150 | 22.1 | 1.43 | 0 |
| sent18 | home | ens_cum | 83/150 | 22.9 | 1.45 | 0 |
| sent18 | lift | cap | 84/150 | 21.8 | 1.54 | 0 |
| sent18 | lift | ens_cum | 80/150 | 22.2 | 1.44 | 0 |
| sent18 | agent | cap | 85/150 | 21.5 | 1.58 | 0.51 / 13.8 |
| sent18 | agent | ens_cum | 87/150 | 21.8 | 1.60 | 0.81 / 20.1 |
| p2 | fixed | - | 73/150 | 22.4 | 1.31 | 0 |
| p2 | stop | cap | 70/150 | 13.9 | 2.02 | 0 |
| p2 | stop | ens_cum | 65/150 | 14.9 | 1.74 | 0 |
| p2 | home | cap | 78/150 | 22.3 | 1.40 | 0 |
| p2 | home | ens_cum | 73/150 | 22.7 | 1.28 | 0 |

- **Means:** (1) Of the free signals, only disagreement among seeds of the same recipe predicts failure, and only moderately (AUC 0.6 to 0.8, rising after step 96). Overlap disagreement between successive chunks is weak, MeanFlow sample spread is near chance pooled, and hand stall points the wrong way on the microwave (success there is the hand holding still on the button). (2) No hand-back loop raises success: every retry row (home, lift, agent) is within 6 successes of `fixed` (a 95% interval on 150 episodes is about plus or minus 8 points), because the MSE policy is deterministic and sees no history, so a re-command from home mostly replays the same failure. (3) Ending the call early saves 27 to 39% of robot time, and a per-task step cap does that at least as well as the signal; on new seeds the ensemble threshold cut more successes than planned (sent18 stop: 61 vs 74 with the cap). (4) Flash-Next choosing the recovery matches `fixed` (87 and 85 vs 85) and adds 14 to 20 s of model time per episode, about as long as the robot time. It chose "retry here" for every microwave hand-back on the cap and backed off or went home on most ensemble hand-backs.
- **Not run:** p2 with the agent; a learned done or value head (the explore-ideas helper owns that); a hand-back that changes the command (a new point from the pointer), which needs the pointer's GPU service; checkpoints whose retries are not deterministic (MeanFlow) in the loop.
- **Files:** results/2026-11-29_policy_only_unsure_{sent18,p2,mf}_*.csv, results/2026-11-29_{policy_only,agent_plus_policy}_loop_*.csv; per-chunk signals and analysis JSON on Bouchet in runs/unsure/.

## Nov 29, 14:49. R3 (shift4 time sampler) at 5k: first from-scratch MeanFlow model whose one-step sample beats the mean
| 5k, 50 episodes per task | PickPlace | OpenDrawer | Microwave | pooled | OpenDrawer open-loop MAE | one-step err (zero_base 0.627) | FM err t > 0.7 |
|---|---|---|---|---|---|---|---|
| R2 mfx_r2_const | 0/50 | 0/50 | 4/50 | 4/150 | 0.176 | 0.875 | 0.332 |
| R3 mfx_r3_shift4 | 0/50 | 2/50 | 7/50 | 9/150 (3.2 to 11.0) | **0.124** | **0.358** | 0.217 |
- One change (the file 47 Sec. 4 sampler). The probe moves the way H1 predicts: the one-step error drops from above the mean-action baseline (0.875) to well below it (0.358), and the noise-end error falls from 0.33 to 0.22. Open-loop MAE 0.124 is the lowest of any from-scratch MeanFlow model on 3 tasks (R0 0.204, run1 20k 0.191). Success barely moves (9 vs 4 of 150, intervals overlap). Prediction "R3 beats R2 at 5k on OpenDrawer by at least 10 points" failed (2 vs 0 of 50); "beats the mean action open-loop" held.
- 10k: R2 Microwave 6/50 so far; R2f 2/150.

### Sun Nov 29 15:23 Agent robustness ablation: NOT VALID as a comparison (rate-limited)
40 parallel CPU jobs called Yale's hosted Flash-Next endpoint at once; it answered HTTP 429 (Too Many Requests), and 46 to 73 of 160 episodes per condition ended on that error (base 73, plan 46, plan_verify 72, plan_verify_retry 69, full 55). What survives: composite tasks 0/100 in every condition (stage progress 2 to 3%); the agent's step judgments: "not done" was right 107/111 (composite, plan_verify) while "done" was wrong 5 of 7, so it catches failures but over-reports success. Atomic rows (base 18/60, full 20/60) are confounded by the errors. Rerun needed with at most a few concurrent endpoint clients and backoff on 429.

### Sun Nov 29 15:30 Composite tasks, full system without retries: Flash-Next + skill first + default time limits + canonical words (+ pointer for points): 0/200
- **What:** STANDING_ORDERS "Explore aggressively" item 4 on the composite tasks. policy/commander/composite_agent.py with `--skill-first` (prompt rule: a skill on the first reply and for every step), `--default-time` (the agent sets no time; each skill runs for its atomic task's RoboCasa horizon, 450 to 1050 steps, capped by robot time left; every demo segment in scenes 0-19 is shorter, max 461 steps), `--canonicalize` (the agent also names object, target, source, direction; canon.py maps them onto the chosen skill's training words; sentence checkpoints get a training-style sentence such as "Pick the bowl from the counter and place it in the cabinet."), and for the points checkpoint `--pointer pointer_v1` (grasp and place points from the images and the canonical names, lifted with depth). Commander: Qwen3.8-Flash-Next via Yale's ycrc-llm endpoint, reasoning_effort high, no structured output, max 8000 tokens, retries 8. Policies on CPU: (a) fs_mse_sentence_all18 300k, (b) fs_mse_points_2d_all18 300k (cams left + wrist). Scenes: demo episodes 0-19 of each target composite set (same as every earlier composite row). No retries/verification layer (the other helper's work). Jobs 35077668 and 35077669 (scavenge, 3 processes per task), code 5a4079b, 200 episodes, 0 LLM errors.
- **Invalid first batch, kept for the record** (notes fullsys_*, jobs 35070172-3): (1) 25 of 200 episodes ended on HTTP 429 from the endpoint (50 clients at once; Chat retried only 5xx; now it retries 429 too, 8278704); (2) the reply format said "target" was for pick-and-place only, so for NavigateKitchen the skill template's "dishwasher" was sent ("Navigate to the dishwasher." while the agent wrote "drive to the sink"), in 43 of 200 episodes. Fixed (4272b07, test) and all 200 rerun. The first batch was also 0/200.

| Task (20 scenes) | Condition | Success | Stages reached (episodes of 20) | LLM calls / ep | Tokens in / out per ep | Wall s / ep | Robot s / ep |
|---|---|---|---|---|---|---|---|
| StackBowlsCabinet | policy alone, demo / horizon | 0/20, 0/20 | smaller moved 3 / 3, larger moved 0 / 2, in cabinet 0, 0 / 0, 0, stacked 0 / 1 | 0 | 0 | 109 / 437 | 22 / 105 |
| StackBowlsCabinet | 8B agent + sentence | 0/20 | smaller moved 4, larger 0, smaller in cab 4, larger in cab 0, stacked 0 | 5.3 | 12.7k / 0.39k | 164 | 83 |
| StackBowlsCabinet | Flash-Next plain + sentence (40 s cap) | 0/20 | 6, 2, 2, 1, 0 | 4.5 | 10.5k / 1.1k | 456 | 103 |
| StackBowlsCabinet | **full system, sentence** | 0/20 | 6, 1, **5**, 1, 0 | 3.1 | 7.0k / 0.73k | 669 | 103 |
| StackBowlsCabinet | **full system, points_2d + pointer** | 0/20 | 5, **5**, 2, **2**, 0 | 3.0 | 6.9k / 0.84k | 777 | 105 |
| KettleBoiling | policy alone, demo / horizon | 0/20, 0/20 | lifted 0 / 3, on burner 0, burner on 0 | 0 | 0 | 208 / 317 | 34 / 75 |
| KettleBoiling | 8B agent + sentence | 0/20 | 0, 0, 0 | 5.0 | 11.3k / 0.32k | 119 | 58 |
| KettleBoiling | Flash-Next plain + sentence | 0/20 | 1, 0, 0 | 3.6 | 8.1k / 0.69k | 332 | 74 |
| KettleBoiling | full system, sentence | 0/20 | 0, 0, 0 | 3.0 | 6.8k / 0.52k | 355 | 75 |
| KettleBoiling | full system, points_2d + pointer | 0/20 | 4, 0, 0 | 3.0 | 6.7k / 0.65k | 543 | 74 |
| WashLettuce | policy alone, demo / horizon | 0/20, 0/20 | water on 0 / 1, lifted 1 / 2, under water 0, washed 0 | 0 | 0 | 185 / 472 | 32 / 82 |
| WashLettuce | 8B agent + sentence | 0/20 | **water on 13**, lifted 1, 0, 0 | 6.7 | 16.1k / 0.40k | 148 | 72 |
| WashLettuce | Flash-Next plain + sentence | 0/20 | 0, 1, 0, 0 | 5.5 | 13.1k / 1.3k | 377 | 80 |
| WashLettuce | full system, sentence | 0/20 | 0, 0, 0, 0 | 3.1 | 6.6k / 0.91k | 421 | 80 |
| WashLettuce | full system, points_2d + pointer | 0/20 | 0, 1, 0, 0 | 3.2 | 6.7k / 0.76k | 619 | 80 |
| DeliverStraw | policy alone, demo / horizon | 0/20, 0/20 | drawer open 0, straw lifted 0, in cup 0 | 0 | 0 | 327 / 709 | 61 / 127 |
| DeliverStraw | 8B / Flash plain + sentence | 0/20, 0/20 | 0, 0, 0 | 7.4 / 7.7 | 18.7k / 0.43k, 19.7k / 1.6k | 156 / 538 | 73 / 122 |
| DeliverStraw | full system, sentence / points | 0/20, 0/20 | 0, 0, 0 | 4.0 / 4.0 | 9.4k / 1.3k, 9.3k / 1.2k | 613 / 540 | 122 / 122 |
| PrepareCoffee | policy alone, horizon | 0/20 | lifted 0, placed 0, pressed 1 | 0 | 0 | 339 | 90 |
| PrepareCoffee | full system, sentence | 0/20 | 0, 0, 0 | 3.2 | 7.2k / 1.3k | 448 | 87 |
| PrepareCoffee | full system, points_2d + pointer | 0/20 | 1, 0, 2 | 3.1 | 7.1k / 0.95k | 474 | 90 |

Totals on the 4 tasks every condition ran (80 episodes, 0 successes everywhere, [0, 5]): stages reached per episode, policy alone 0.05 (demo) and 0.15 (horizon); 8B agent 0.28; Flash plain 0.16; full system sentence 0.16, points 0.24. Episodes with at least one stage: 4, 10, 18, 9, 7, 14. Flash-Next plain (note flash_ycrc, job 35046758, code 031f3e0, default reasoning, 40 s cap) is an earlier run that was never written up; it is the reference for "same model, none of the full-system pieces". Wall seconds are CPU episodes with 15 in parallel per job, not a speed measure; LLM seconds per episode were 38 (sentence) and 32 (points).
- **Why it fails:** every one of the 599 skills stopped on its time limit (`max_seconds`), none on success. With default times a skill takes 30 to 52 robot seconds, so an episode fits about 3 skills (3.0 per episode, 94 robot s of 75 to 127): 80 and 84 of 100 episodes ran out of robot time, against 9 to 21 of 80 for the 8B agent with its own short caps (5.3 to 7.4 skills). The skill has no done signal on a composite (it only stops on the whole task's success), so after a step finishes, or fails, it runs on for the rest of its default time. The default time limit removes the agent's chance to retry inside the horizon.
- **Canonical words** changed what the policy read as intended (e.g. "pick up the larger blue bowl from the counter and place it in the open cabinet" became "Pick the bowl from the counter and place it in the cabinet."; kettle onto "pan on stove"), but the first pick-and-place still fails as before (kettle lifted 0/20 with the sentence policy; lettuce lifted 0 to 1/20).
- **Pointer** confidence in composite kitchens is low (median visibility x peak 0.04 grasp, 0.016 place, against held-out atomic scenes where it was accurate): the points come from an image model trained on atomic scenes. Still, the points checkpoint lifts more objects (StackBowls larger bowl 5/20 vs 1/20; kettle 4/20 vs 0/20); single run, one seed each.
- **Lost:** the 8B agent's faucet stage (13/20) does not appear with Flash-Next in any condition: Flash-Next starts WashLettuce with the pick-and-place (15 of 20 first skills), the 8B agent with the faucet.
- **Gate 3 still not met** (0 successes in every condition, now 6 agent conditions and 2 policy-alone budgets).
- **Not run:** retries/verification (other helper); default time with a learned or checked step-done stop; agent alone on composites; seeds beyond one.
- CSVs: results/2026-11-29_agent_plus_policy_composite_fullsys2_{sentence,points2d_ptr}_<task>.csv (valid); fullsys_* (invalid, see above); flash_ycrc_* (Flash plain). Table: `python scripts/composite_summary.py "label=glob" ...`.

### Sun Nov 29 16:00 Per-subtask statistics at evaluation only, old 18-task checkpoint: no help, slightly worse (followups item 1a)
fs_mse_sentence_all18 300k, scripted subtask sentences, demos 0-19, RUA_SEG_STATS=runs/segstats_all16.json (arrays 35083843 demo, 35083844 horizon; every chain row logged `per_subtask:<name>`). Compare with the policy-alone rows of the 06:40 table (atomic statistics, same scenes).

| Task (20 demos) | Budget | Success | Stages reached, segment stats | Same, atomic stats (06:40) |
|---|---|---|---|---|
| StackBowlsCabinet | demo | 0/20 | smaller moved 1, others 0 | smaller moved 3 |
| StackBowlsCabinet | horizon | 0/20 | smaller moved 1, larger moved 1 | smaller 3, larger 2, stacked 1 |
| KettleBoiling | demo / horizon | 0/20, 0/20 | none | none / lifted 3 |
| WashLettuce | demo / horizon | 0/20, 0/20 | none | lifted 1 / water on 1, lifted 2 |
| DeliverStraw | demo / horizon | 0/20, 0/20 | none (drawer never open) | none |
| PrepareCoffee | demo / horizon | 0/20, 0/20 | pressed 2 / pressed 1 | (demo not in table) / pressed 1 |

Stage events summed over the 4 tasks in both tables: 3 with segment stats against 16 with atomic stats; 0 successes in 200 episodes either way.
- **Means:** eval-only stats cannot test the dead-dim hypothesis. The old policy was trained to output stage-1 -1 on dims that were constant in the atomic task; segment stats unnormalize -1 to the segment minimum, which for base dims is often a full-speed command (e.g. base x -1.0 for PickPlaceCounterToStove, TurnOnSinkFaucet, PickPlaceCounterToSink; base x/y/yaw -0.86/-0.84/-0.63 for OpenDrawer). So the base drives at a constant speed instead of standing still, and the stage counts fall. The dead dims are not shown to be the cause of the composite failures by this run, and they are not ruled out either: only the fine-tune (`compft_sentence_all18_60k_segstats`, trained with the same statistics) tests it. `--seg-stats` now says it is a diagnostic only.
- CSVs: results/2026-11-29_policy_only_segstats_eval300k_{demo,horizon}_<task>_s{0,5,10,15}.csv (40 files, 200 episodes).

## Nov 29, 16:00. Home the arm before handing over to the policy
- **Question:** the hand-off test (Nov 29, 15:00) found that off-path arm starts cost 20 to 30 points and the HexaShell agent's real hand-off poses cost 31 (48% to 17%). Does driving the arm back to a demo-like start pose before the policy's first chunk recover that?
- **Method.** `policy/homing.py`: the home pose is the median frame-0 gripper position and mean rotation in the robot base frame over all of a task's demos (state16 entries 7:14; 500 to 543 demos per task, `policy/home_poses.json`). It is the robot's initial pose: the 18 tasks agree within 0.1 cm and 0.3 deg; demos spread around it by 1.4 cm and 2.7 deg (median). Homing drives the gripper there with the env's own arm controller (OSC_POSE deltas, base still, gripper opened), stops within 1 cm and 0.05 rad or after 100 motion steps, then holds still 5 steps. In `policy/handoff.py` the condition suffix `_home` adds homing after the start state is set up; its steps count against the horizon. Same checkpoint, held-out demos, seeds and offsets as the 15:00 runs (fs_mse_sentence 20k, smoke_heldout50, 50 per task, paired), code e6a1f34, job 35085437. The no-homing conditions were rerun in the same job: they agree with the 15:00 run on 148/150 (agent) and 141/150 (pert0) episodes.

**Smoke tasks, 150 paired episodes per condition**

| condition | PickPlace | OpenDrawer | Microwave | all 3, % [95% CI] | paired vs no homing (lost / gained) | homing steps, median (p90, max) |
|---|---|---|---|---|---|---|
| start (15:00 run) | 13/50 | 34/50 | 25/50 | 72/150 = 48.0 [40, 56] | | |
| start_home | 9/50 | 31/50 | 26/50 | 66/150 = 44.0 [36, 52] | 17 / 11 vs start (p = 0.34) | 7 (9, 10) |
| pert0 (arm moved 5-20 cm) | 10/50 | 13/50 | 17/50 | 40/150 = 26.7 [20, 34] | | |
| pert0_home | 11/50 | 30/50 | 25/50 | 66/150 = 44.0 [36, 52] | 15 / 41 (p = 7e-4) | 15 (21, 105) |
| agent (HexaShell hand-off poses) | 4/50 | 17/50 | 2/50 | 23/150 = 15.3 [10, 22] | | |
| agent_home | 13/50 | 30/50 | 23/50 | 66/150 = 44.0 [36, 52] | 3 / 46 (p = 7e-11) | 21 (49, 105) |

- Homing ends 0.6 to 0.9 cm and about 2 deg from the home pose (median). It hits the 100-step cap in 11 of 150 agent episodes (Microwave hand-offs with the wrist turned 78 to 152 deg) and 1 pert0 episode; even those mostly recover (Microwave agent 2/50 to 23/50).
- **Means:** homing removes the off-path gap. Both perturbed starts return to the clean-start level (44.0% each against 48.0% from the demo's frame 0, 44.0% from frame 0 plus homing); start_home vs start is not a significant change (p = 0.34). The cost is about 1 s of robot time (7 to 21 steps at 20 Hz). For the system: run_skill should home the arm before the policy when the arm is off its start pose; the agent need not be told.

**18 tasks, fs_mse_sentence_all18 300k, agent hand-off poses, last 25 demos per task (training scenes), 450 paired episodes** (job 35085438, code e6a1f34). The 9 recorded hand-offs come from the smoke tasks; tasks without their own use all 9 in turn.

| task | agent | agent_home | lost / gained |
|---|---|---|---|
| CloseBlenderLid | 1/25 | 0/25 | 1 / 0 |
| CloseFridge | 17/25 | 19/25 | 3 / 5 |
| CloseToasterOvenDoor | 8/25 | 14/25 | 1 / 7 |
| CoffeeSetupMug | 7/25 | 9/25 | 5 / 7 |
| NavigateKitchen | 0/25 | 1/25 | 0 / 1 |
| OpenCabinet | 16/25 | 20/25 | 2 / 6 |
| OpenDrawer | 17/25 | 24/25 | 1 / 8 |
| OpenStandMixerHead | 9/25 | 9/25 | 4 / 4 |
| PickPlaceCounterToCabinet | 12/25 | 11/25 | 4 / 3 |
| PickPlaceCounterToStove | 5/25 | 5/25 | 2 / 2 |
| PickPlaceDrawerToCounter | 7/25 | 11/25 | 5 / 9 |
| PickPlaceSinkToCounter | 9/25 | 16/25 | 1 / 8 |
| PickPlaceToasterToCounter | 9/25 | 17/25 | 0 / 8 |
| SlideDishwasherRack | 10/25 | 20/25 | 1 / 11 |
| TurnOffStove | 4/25 | 9/25 | 2 / 7 |
| TurnOnElectricKettle | 10/25 | 16/25 | 3 / 9 |
| TurnOnMicrowave | 0/25 | 5/25 | 0 / 5 |
| TurnOnSinkFaucet | 15/25 | 17/25 | 4 / 6 |
| all 18 | 156/450 = 34.7 [30, 39] | 223/450 = 49.6 [45, 54] | 39 / 106 (p = 2.4e-8) |

- Against the clean start from the 15:00 run (17 tasks without CloseBlenderLid, same demos and seeds): start 271/425 = 63.8%, agent 155/425 = 36.5%, agent_home 223/425 = 52.5%. Homing recovers 16 of the 27 points lost, not all (agent_home vs start: 84 lost, 36 gained, p = 1.4e-5).
- What is left: homing hit the 100-step cap in 26 of 425 episodes and then succeeded once (1/26); 21 of those come from one hand-off (Microwave seed 1009, 34 cm and 78 deg off), which the controller does not undo in 100 steps. Without the capped episodes agent_home is 222/399 = 55.6%. The largest move (72 cm, 152 deg) recovers from 3/36 to 15/36, below start, so the long agent moves likely also disturb the scene (doors, objects) on the way, which homing cannot undo.
- Homing cost: median 20 steps (1 s), ends 0.64 cm and 2.0 deg from the home pose.
- **Not run:** a larger homing cap or a joint-space home (`robot.home()`-style) for the capped hand-off; hand-offs with the agent's base moves.

## Sun Nov 29 16:30. Self-improvement round 1: training on the policy's own successes gives no gain (More avenues item 4; PROPOSALS file 70 B1)
**What was run.** Checkpoint fs_mse_sentence 20k (3 smoke tasks, regression head, left + wrist, held-out-50 split). Collection (policy/self_collect.py, jobs 35070214 and 35075071, CPU): the eval loop on new seeds 5000+ (target kitchens, never the eval seeds 1000-1099), recording every step's left/right/wrist image (256 px, JPEG q95), 16-number state and the executed action. Collection success: OpenDrawer 299/600 (49.8%), TurnOnMicrowave 289/600 (48.2%), PickPlace 256/960 (26.7%). The first 200 successes per task (by seed) became virtual tasks `<Task>__self_r1` (137,323 frames; PickPlace 49,978, OpenDrawer 51,187, Microwave 36,158). Replay test: the saved actions, replayed from the same seed, succeed at the same step in 3 of 3 checked episodes.
Fine-tunes from the 20k checkpoint, 5k steps, batch 64, lr 3e-5 head / 1.5e-5 vision, warmup 250, cosine, seed 0, one change between them: **si_r1_self** = demos + own successes, uniform over frames, so 30.4% of frames are own rollouts (137k of 452k); **si_r1_democtrl** = demos only (same steps, so the gain is not just more steps). Scored by the watcher on seeds 1000-1099, 100 episodes per task.

| Checkpoint | OpenDrawer | PickPlace | Microwave | All 3 |
|---|---|---|---|---|
| fs_mse_sentence 20k (Nov 27) | 46/100 | 26/100 | 43/100 | 115/300 = 38.3% [33.0, 43.9] |
| si_r1_democtrl (+5k demos) | 52/100 | 29/100 | 56/100 | 137/300 = 45.7% [40.1, 51.3] |
| si_r1_self (+5k demos + own) | 52/100 | 26/100 | 47/100 | 125/300 = 41.7% [36.2, 47.3] |

- **Own successes do not help.** Against the control, self is -12 episodes (-4.0 points). Paired by seed: self wins 24 scenes the control loses, the control wins 36 the self run loses (sign test p about 0.15, so "no gain", not "harm"). Prediction (file 70 B1, +10 to 20 points on tasks above 5%): **not met** on any task (OpenDrawer 0, PickPlace -3, Microwave -9 vs control).
- **The extra steps alone help**: the control gains 22 episodes over the 20k checkpoint (+7.3 points, mostly Microwave 43 to 56). The original run ended at lr 0 after cosine, so a short low-lr second pass is worth testing as its own change on other checkpoints.
- Likely why: final training loss is lower with own data mixed in (0.104 vs 0.173 at step 5000), so the own rollouts are easy targets that repeat what the policy already does and dilute the human demos. Own successes add no scenes the policy cannot already solve.
- One seed. Seed 1 of both runs queued (pool S: si_r1_self_s1, si_r1_democtrl_s1); the watcher scores them.
- **Not run:** round 2, composite first stages, unseen kitchens (no signal to iterate on); hard-scene filtering (keep only successes on scenes where a second rollout fails); per-task mixing ratios; the 18-task checkpoint.

## Nov 29, 16:24. Ladder at 10k: MeanFlow starts to work with warmup + constant lr, more with the shift4 sampler
| 10k, 50 episodes per task | PickPlace | OpenDrawer | Microwave | pooled (Wilson 95%) |
|---|---|---|---|---|
| R2 mfx_r2_const | 0/50 | 8/50 | 6/50 | 14/150 = 9.3% (5.6 to 15.1) |
| R2f mfx_r2f_frozen | 0/50 | 2/50 | 0/50 | 2/150 = 1.3% (0.4 to 4.7) |
| R3 mfx_r3_shift4 | 0/50 | **16/50** | 7/50 | **23/150 = 15.3%** (10.4 to 22.0) |
- For scale: R0 (5k, cosine to 0) 4/300; run1 (batch 64, cosine) 0/50 drawer at 10k; regression abl_mse 22/50 drawer at 5k. R2 at 10k probe: one-step error 0.759, open-loop 0.150 (just under the mean action). R3 raw_mse spiked to 40 around step 12.3k (logged, training continued). 15k and 20k pending; R1, overfit runs (mfx_of_r2, mfx_of_r3) and R2w now running or queued.

**Agent plus policy with homing (running when written, 16:40).** Prompt v3 (skill first) with `SKILL_HOME=1` against plain v3, both on new seeds 1010-1019 (not the 1000-1009 seeds the prompts were tuned on), 3 smoke tasks, pretrain split, Qwen3.8-Flash-Next on ycrc-llm (free), all18 300k sentence policy, CPU jobs (SAM 3 on CPU). Jobs: v3 35086723-5 (+ 35093708/10/12 for seeds 1019-1017), v3+home 35089458-60 (+ 35093709/11/13). Records: `$PROJ/apollo-lab/HexaShell_bench/results/agent_plus_policy_pretrain/sentence_all18_300k_prompt_v3{,_home}_s1010/`. Episodes take 2 to 35 min on CPU; 18 of 60 done at 16:36. Check that homing ran: the `run_skill` events carry `policy.home` (at step 0 it costs only the 5 still steps, e.g. TurnOnMicrowave 1010: 1.0 cm / 2.5 deg from home, no motion needed). Since v3 calls run_skill at step 0 in most episodes, homing can only change the later calls; expect a small effect here, unlike the off-path hand-offs above. Summary when done: `python3 scripts/hexashell_skill_summary.py <records dir> --seeds 1010-1019`, CSVs via `scripts/william/records_to_csv.py` (each job also writes `results/<date>_agent_plus_policy_pretrain_prompt_v3{,_home}_s1010_<Task>[_b].csv` on Bouchet).

## Nov 29, 16:45. Scripted retries with an oracle check, finish-the-job, and the seam factor (PROPOSALS items 1, B3, 4, 5)
- **Tested.** fs_mse_sentence_all18 300k (MSE, z0 = 0: deterministic and memoryless), 18 atomic tasks x 50 seeds (1000-1049), target split, policy on CPU (Bouchet). No LLM. A privileged success check (`env._check_success()`, simulator ground truth) decides whether to retry: an **oracle**, so these are upper bounds for a retry loop with a perfect check. `policy/retries.py`: try 1 is ceil(H/3) steps (H = task horizon); the variants then branch from a saved simulator state: **here** (re-command from where the arm stopped; for this policy that is the same as running longer), **home** (open the gripper and drive the hand back to its reset pose with a scripted P controller, about 2-7 s; if still more than 3 cm off after 120 steps, reset the arm joints directly, flagged `home_teleport`), **jitter** (B3: from where it is, N(0, 0.1) added to the hand position and rotation actions for the rest of the episode, about 5 mm per step; resampling the policy's noise is not possible for an MSE checkpoint). Two budgets: **H** (3 tries inside the task horizon, the baseline's robot time) and **3H** (3 tries of a full horizon each, labeled extra robot time). Item 4 extra: OpenDrawer and OpenCabinet seeds 1050-1099. Item 5: `policy/seam.py`, 5 composites x 50 demos.
- **Sanity.** here_H (continue to H) 458/900 = 50.9% against the GPU baseline 463/900 = 51.4% on the same seeds (per task within a few episodes; OpenStandMixerHead and TurnOnElectricKettle identical). Snapshot/restore is close but not bit-exact (at most 0.015 in the state after 48 steps; MuJoCo's warm start is not saved).

**Item 1 and B3: 900 episodes per condition, paired (same task and seed)**

| condition | success | % [95% CI] | paired vs reference (only this / only reference) |
|---|---|---|---|
| try 1 alone (H/3) | 160/900 | 17.8 [15.4, 20.4] | |
| here, H (= baseline) | 458/900 | 50.9 [47.6, 54.1] | reference |
| home, 3 tries in H | 352/900 | 39.1 [36.0, 42.3] | 41 / 147 vs here_H |
| jitter, 3 tries in H | 491/900 | 54.6 [51.3, 57.8] | 56 / 23 vs here_H |
| here, 3H (run 3x longer) | 493/900 | 54.8 [51.5, 58.0] | 35 / 0 vs here_H |
| home, 3 tries of H | 523/900 | 58.1 [54.9, 61.3] | 35 / 5 vs here_3H |
| jitter, 3 tries of H | 504/900 | 56.0 [52.7, 59.2] | 17 / 6 vs here_3H |

- Per task (here_H -> home_3H): biggest gains TurnOnMicrowave 25 -> 40, OpenDrawer 36 -> 42, CloseToasterOvenDoor 31 -> 37; jitter_H's biggest: CloseBlenderLid 4 -> 11, TurnOnMicrowave 25 -> 36, TurnOffStove 12 -> 17. Homing inside H loses most on tasks whose successes come late (PickPlaceToasterToCounter 40 -> 18, OpenDrawer 36 -> 12, TurnOnSinkFaucet 38 -> 23): try 1 (H/3) rarely finishes them and the homed retries do not have time.
- Homing: physical homing reaches 0.9 cm (median) in the H budget; after a full failed horizon it gets stuck more often (joint reset in 240 of 442 3H retries, those rescued 18/240; physical homing rescued 47/202).
- **Means:** with a perfect check, retrying is worth about +7 points on the 18 tasks, and only if the robot gets extra time: 3 horizons with homing 58.1% vs 54.8% for simply running 3 horizons and 50.9% for one. Inside the baseline's time, homing between tries costs 12 points (time spent homing and restarting a memoryless policy from scratch); small action noise without homing gains 3.7 points at no time cost and is the only retry that helps inside H. The research agent's 62-70% is not reached by any variant (best 58.1%, CI upper bound 61.3%).

**Item 4: finish the job (OpenDrawer, OpenCabinet, 100 seeds each, oracle open fraction)**
- At the end of a full-horizon call, partly open (0.05 to below the success threshold) is rare: drawers 0 of 23 failures (all below 0.05: the policy never caught the handle), cabinets 7 of 26. Of those 7: one more call finishes 1/7 (here, home or jitter alike); two more calls 4/7 (here), 3/7 (jitter), 2/7 (home).
- With shorter calls (H/3), partly open is common: drawers 29 of 90 failures, cabinets 28 of 73. Re-calling from where it is finishes the job in 29/29 drawers and 24/28 cabinets (53/57 = 93%; jitter 55/57); homing first drops this to 8/29 and 20/28 (pulling away loses the grasp).
- **Means:** a partly open door means the policy was mid-motion; re-calling run_skill from where it stopped almost always finishes it. Never home between calls in that case. At full-horizon calls the drawer failures are "never moved", which re-calling does not fix (1/23), while homing then retrying fixes 11/23.

**Item 5: seam factor (5 composites x 50 demos, stage flags from policy/composite.py progress checks)**

| task, stage k | from demo's own state at k | after the policy ran k-1 from its demo state | ... given stage k-1 succeeded |
|---|---|---|---|
| DeliverStraw 1 (pick straw) | 29/50 | 0/50 | 0/0 (drawer opened 0/50) |
| StackBowlsCabinet 1 (place small bowl in cabinet) | 19/50 | 0/50 | 0/0 (bowl lifted 0/50) |
| StackBowlsCabinet 2 (pick large bowl) | 2/50 | 1/50 | 0/19 |
| PrepareCoffee 1 (place mug) | 3/42 | 0/46 | 0/0 |
| PrepareCoffee 2 (press start) | 2/50 | 0/50 | 0/7 |
| KettleBoiling 1, 2 | 1/50, 0/50 | 0/50, 1/50 | 0/0, 0/1 |
| WashLettuce 1, 2 | 0/50, 0/50 | 0/50, 0/50 | 0/0, 0/0 |

- First stages from the demo's start: 0/50 on every task (open drawer, pick mug, pick kettle, turn on water, pick small bowl). Excluded: rows where the stage flag is already true at its start (StackBowls "stacked" 48/50 at the start of stage 3: that check is not usable; PrepareCoffee "placed" 8/50).
- **Means:** the seam factor cannot be measured at this skill level: stage k-1 almost never succeeds, so there are 27 conditional cases in all, with 0 successes where the demo-start rates predict about 1. What the table does show: later stages work from the demo's state (straw pick 58%, bowl into cabinet 38%) but never from the policy's own preceding attempt, because that attempt failed. Composites are blocked by the first skill, not by the seam.
- CSVs: results/2026-11-29_policy_only_oracle_retries_all18.csv (900 x 7 conditions), results/2026-11-29_policy_only_oracle_retries_doors_s1050.csv, results/2026-11-29_policy_only_seam_factor.csv. Summaries: `python -m policy.retries_summary retries|seam <csv>`.

## Nov 29, 17:30. Easy chain ladders: one seam drops the next step to about zero (followups item 6)
- **Setup.** fs_mse_sentence_all18 300k, policy alone, scripted commander, target split, one kitchen scene per chain so no step needs navigation (policy/ladder.py; scavenge jobs 35070505-07, CPU). Chains: cab = OpenCabinet -> PickPlaceCounterToCabinet -> OpenDrawer; sink = TurnOnSinkFaucet -> PickPlaceSinkToCounter -> OpenCabinet; fix = TurnOnSinkFaucet -> OpenCabinet -> OpenDrawer. Modes: gated (next sentence the moment the step's check passes, stop at the first miss), blind (every step runs its full budget), alone k (step k by itself from the robot's start pose, earlier effects set by privileged reset). Scenes: seeds valid in every cell; 46 cab, 30 fix, 32 sink (not 50: 9 shards crashed on asset loading or out of memory, plus scenes where a fixture is over 1 m away). Merged CSVs: results/2026-11-29_policy_only_ladder_sentence_all18_300k_<chain>_<mode>.csv (15 files). Summary: `python scripts/ladder_summary.py results/parts/ladder_sentence_all18_300k`.

| chain, step | alone | gated, given step k-1 passed | seam factor | blind, given k-1 passed / failed | gated rung (all k steps) |
|---|---|---|---|---|---|
| cab 1 open cabinet | 43/46 = 93% [82, 98] | 38/46 = 83% [69, 91] | (0.88, step 1 noise floor) | 33/46 | 38/46 |
| cab 2 milk into cabinet | 19/46 = 41% [28, 56] | 1/38 = 3% [0, 13] | 0.06 | 0/33 / 0/13 | 1/46 = 2% [0, 11] |
| cab 3 open drawer | 0/46 = 0% [0, 8] | 0/1 | undefined | - / 0/46 | 0/46 |
| sink 1 faucet on | 14/32 = 44% [28, 61] | 12/32 = 38% [23, 55] | (0.86) | 15/32 | 12/32 |
| sink 2 mushroom to plate | 14/32 = 44% [28, 61] | 0/12 = 0% [0, 24] | 0.00 | 0/15 / 0/17 | 0/32 = 0% [0, 11] |
| sink 3 open cabinet | 14/32 = 44% [28, 61] | never reached | - | - / 3/32 | 0/32 |
| fix 1 faucet on | 15/30 = 50% [33, 67] | 14/30 = 47% [30, 64] | (0.93) | 14/30 | 14/30 |
| fix 2 open cabinet | 16/30 = 53% [36, 70] | 0/14 = 0% [0, 22] | 0.00 | 1/14 / 2/16 | 0/30 = 0% [0, 11] |
| fix 3 open drawer | 1/30 = 3% [1, 17] | never reached | undefined | 0/3 / 0/27 | 0/30 |

- **Pooled step 2 (one seam):** gated 1/64 = 1.6% [0.3, 8.3] after a passed step 1, against 49/108 = 45.4% [36.3, 54.8] alone: seam factor about 0.03 (upper end about 0.18 from the gated interval). Step 3 alone is near zero on cab (0/46) and fix (1/30): the seam factor is undefined there, as with the held-out chain (journal 13:12). On sink step 3 the alone rate is 44%, but no chain reached it.
- **Why.** Blind mode shows the cause is not the previous step's outcome: step 2 fails just as often after step 1 failed as after it passed (blind 1/62 after a pass, 2/46 after a fail, pooled). At the start of step 2 the hand is 0.44 m (cab) to 0.61 m (sink, fix) from its start pose, while the base has not moved (under 1.2 cm, under 2 degrees). The memoryless policy is handed a new sentence from an arm pose no demo of that task starts from. This matches the hand-off result (journal 15:00: 5-20 cm off the demo path costs 21-29 points); 40-60 cm costs nearly everything.
- **Against the literature (related_notes W3, 2610.10810).** Their benchmark mean is a 45% relative drop over one seam (factor 0.55) and 51% over two; the 0.37 factor is their worst-case tail. Ours is about 0.03 over one seam: far below even their tail. Their skills hand over in a pose the next skill tolerates; ours do not, because nothing homes the arm between steps. Over two seams we have no number (step 2 never passes).
- **Means for the system:** chaining atomic skills through a memoryless policy needs the arm reset to a demo-like start between calls (home first, as in followups 13c and 19, or the scripted homing of policy/retries.py) before the seam factor can be measured at all. Next: rerun the gated ladder with homing between steps (policy/retries.py has the P-controller homing), same seeds; prediction: step 2 returns to within 15 points of its alone rate.
- **Not run:** the ladder with homing; other checkpoints (points formats); a 50-scene top-up of the crashed shards.

## Nov 29, 17:35. Progress monitor on all 150 rollouts: the 94-episode reading holds and gets stronger (followups item 11)
- Array 35072860 complete (fs_mse_sentence 20k, 3 smoke tasks x 50, monitor logged, actions unchanged). Reran `policy.explore_signals` and `policy/explore_rules.py` on Bouchet; outputs in results/explore/signals_sentence_20000_monitor.jsonl and results/explore/handback_rules_sentence_20000.txt (replacing the 94-episode versions). Table in docs/explore_ideas.md, Idea 1.
- 63/150 successes (drawer 24/50, pick-place 13/50, microwave 26/50). AUROC for success: max progress 0.22 pooled (drawer 0.46, pick-place 0.14, microwave 0.10); final progress 0.39 pooled (drawer 0.78, pick-place 0.33, microwave 0.22). Final-progress medians success / failure: 0.92 / 0.98 pooled.
- A "done" rule (progress >= 0.95 on two chunks) fires on 59/87 failures = 67.8% [57.4, 76.7] and on 1/63 successes = 1.6% [0.3, 8.5]. It says "done" mainly when the skill failed.
- As a stuck detector (plateau 160 steps) it now loses 3/63 = 4.8% [1.6, 13.1] of successes at 75% of robot steps, against 1/63 = 1.6% [0.3, 8.5] at 68% for a plain 400-step cap. At 94 episodes it tied the cap; with all 150 it is worse.
- Decision: drop the demo-only progress head. Monitor v2 (trained on rollout failures with success labels) stays third in the explore list, gated on final-state AUROC > 0.9 on all 3 tasks.

## Nov 29, 18:00. Unseen kitchens: new style costs most, new objects nothing; point-map policies keep the most in all-new kitchens (followups item 8)
- **Run.** Policy alone, perfect commands, 3 smoke tasks x 50 episodes (seeds 1000-1049), CPU, `RUA_SCENES` presets in policy/sim.py (target pairs layout i with style i, i = 1..10). Row check: the first factor arrays (35070195-98) were short (36-46 of 50 rows in 11 of 12 cells: the old eval.py int64 crash hit both the first pass and the retry), and heldout_pre plus all_new points_2d OpenDrawer had 0 rows (scavenge node without EGL). Those 15 cells were rerun on day (35104199-35104204, same RUA_SCENES and NOTE); every cell below now has 50 rows, seeds 1000-1049. The short CSVs are kept on Bouchet in results/parts/unseen_short_backup_20261129/.

**Factors, fs_mse_sentence_all18 300k** (target row = the 300k 18-task CSVs, same seeds)

| scenes | drawer | pick-place | microwave | pooled | vs target |
|---|---|---|---|---|---|
| target (seen pairs) | 33/50 = 66% [52, 78] | 21/50 = 42% [29, 56] | 27/50 = 54% [40, 67] | 81/150 = 54% [46, 62] | 1.00 |
| off-diagonal (seen layouts and styles, new pairs) | 36/50 = 72% [58, 83] | 23/50 = 46% [33, 60] | 17/50 = 34% [22, 48] | 76/150 = 51% [43, 59] | 0.94 |
| new objects (target kitchens, pretrain objects) | 31/50 = 62% [48, 74] | 19/50 = 38% [26, 52] | 28/50 = 56% [42, 69] | 78/150 = 52% [44, 60] | 0.96 |
| new layout (layouts 11-60, seen styles) | 36/50 = 72% [58, 83] | 19/50 = 38% [26, 52] | 4/50 = 8% [3, 19] | 59/150 = 39% [32, 47] | 0.73 |
| new style (seen layouts, styles 11-60) | 26/50 = 52% [39, 65] | 15/50 = 30% [19, 44] | 10/50 = 20% [11, 33] | 51/150 = 34% [27, 42] | 0.63 |
| all new (RoboCasa pretrain split, A1d run 35072952) | 22/50 = 44% [31, 58] | 13/50 = 26% [16, 40] | 3/50 = 6% [2, 16] | 38/150 = 25% [19, 33] | 0.47 |

- New objects and new pairings cost nothing pooled. New style (textures and fixture models) costs most and hurts all three tasks; new layout hurts only the microwave (54% to 8%), where the drawer and pick-place hold. Together (all new) the loss compounds to 0.47. The early read at about 11 episodes per cell (style worst, objects least) holds.
- The all-new row comes from the A1d run (`RUA_SPLIT=pretrain`: layouts and styles 11-60 sampled by RoboCasa, pretrain objects), not from `RUA_SCENES=all_new`; same kind of kitchens, not the same scene list.

**Formats on all-new kitchens (`RUA_SCENES=all_new`), 20k smoke checkpoints, one seed each**

| checkpoint | target (seeds 1000-1049) | all new | ratio |
|---|---|---|---|
| fs_mse_sentence (color) | 62/150 = 41% [34, 49] | 18/150 = 12% [8, 18] | 0.29 |
| fsc_points_2d (color + 2D dot) | 44/150 = 29% [23, 37] | 14/150 = 9% [6, 15] | 0.32 |
| fsc_points_3d_rgb (color + 3D point tokens) | 71/150 = 47% [40, 55] | 11/150 = 7% [4, 13] | 0.15 |
| fsc_points_3d (point map instead of color) | 68/150 = 45% [38, 53] | 42/150 = 28% [21, 36] | 0.62 |
| fsc_points_3d_dist (point map + distance) | 83/150 = 55% [47, 63] | 53/150 = 35% [28, 43] | 0.64 |
| fs_mse_sentence on heldout_pre (layouts and styles 46-60) | 62/150 | 19/150 = 13% [8, 19] | 0.31 |

- Per task on all new: points_3d drawer 21/50, pick-place 18/50, microwave 3/50; points_3d_dist 29/50, 18/50, 6/50; sentence 6/50, 7/50, 5/50. The microwave fails in new kitchens for every format.
- **Means:** what breaks in new kitchens is mostly appearance (style), and policies that see a point map instead of color keep about twice the share of their success (0.62-0.64 vs 0.15-0.32 for the color policies). This is next_experiments item 9's prediction ("better on held-out") on new kitchens rather than new objects. One seed and 3 tasks; the depth here is clean simulator depth (point maps fail under sensor noise they did not train on, findings Nov 29 06:30).
- heldout_pre is the baseline for `fs_mse_sentence_pre45` (trained with pretrain demos of layouts and styles up to 45): 19/150 to beat.

**Failure taxonomy (saved trajectories, sentence 300k, failed episodes; `policy.failures` for pick-place, hand motion for the others)**
- Pick-place: never reached the object (gripper never within 6 cm) in 32 of 35 failures under new style, against 19 of 27 (off-diagonal), 20 of 31 (new layout), 19 of 31 (new objects); the rest are missed grasps. No drops or wrong places in any cell. With new textures the policy mostly does not find the object.
- Drawer and microwave: 92-100% of failures keep moving until the horizon (the hand is still for the second half in at most 3 per cell). The hand-motion rule does not separate causes for these tasks; video would be needed.
- **Next:** score `fs_mse_sentence_imgaug` (color augmentation) on new_style and all_new when it finishes; if style is the cause it should close most of the 0.63. Then RoboCasa's generative textures. A point-map 18-task run would test the format result at scale.
- **Not run:** seeds other than 1000-1049; a second training seed of any format; the 18-task point-map checkpoints in new kitchens; video review of drawer and microwave failures.

## Nov 29, 18:00. Ladder at 15k to 20k: R2 keeps improving; R3 (shift4) diverges after about 12k
| rung | 5k | 10k | 15k | 20k (100 per task) |
|---|---|---|---|---|
| R2 mfx_r2_const | 4/150 | 14/150 | 23/150 (Drawer 8, Micro 15, Pick 0) | pending |
| R2f mfx_r2f_frozen | 0/150 | 2/150 | 4/150 | 15/300 (Drawer 5, Micro 10, Pick 0) |
| R3 mfx_r3_shift4 | 9/150 | 23/150 (Drawer 16) | **4/150** | pending |
- **Train curves (raw_mse median per 1k steps):** R2 1.17 (1k), 1.49 (5k), 0.71 (10k), 0.70 (15k), 0.39 (20k): falling once the constant lr has run a few thousand steps. R3 1.17, 2.41, 1.72 (10k), then 11.7 (13k), 61 (14k), 111 (18k): the loss blows up and success falls from 23 to 4 of 150. The one-demo run with shift4 (mfx_of_r3) blew up the same way at about 5k (raw_mse mean 4,138), while the R2-sampler one-demo run did not (0.24).
- **Means:** the shift4 sampler speeds learning early (best 10k score of any MeanFlow run here) but makes MeanFlow unstable at constant lr 1e-4 with our clip 1.0. File 47 Sec. 4 item 9 anticipates this ("if raw_mse spikes, switch to the iMF target or a Pseudo-Huber loss"). Not tried yet. No validation loss exists: R0 trained on all demos, so every rung does too; the open-loop and probe numbers are on training frames.

### Sun Nov 29 19:00 Agent robustness ablation, rerun throttled: no agent layer helps; composites 0/100 in every condition (followups items 10, 15)
What ran: the Nov 29 15:23 ablation (invalid, 29 to 46% of episodes ended on HTTP 429) rerun with at most 4 requests in flight to Yale's Flash-Next endpoint across all our jobs (lock-directory slots, docs/vlm_commander.md "Sharing Yale's endpoint") and backoff with jitter on 429/5xx. Valid episodes from the first run were kept (code 8a94cee); only the 315 episodes that ended on `llm_error` were rerun (code bcd52af1 / 6f58e171, same prompts and flags). 6 CPU jobs, about 2 h 15 min. Result: 800/800 valid episodes, 0 HTTP retries needed at 4 slots (each call about 85 s; episodes waited about 11 min each for a slot). Policy: fs_mse_sentence_all18 300k; all conditions use --canon. 5 composite tasks x demo scenes 0-19, 3 smoke tasks x seeds 1000-1019. CSVs results/2026-11-29_agent_plus_policy_robust_robust_<cond>_throttled.csv; table `python scripts/robust_agent_summary.py results/*robust_robust_*_throttled.csv`.

| condition | composite success | composite stages | atomic success [95% CI] | atomic paired vs base (gained/lost) | LLM calls (comp / atomic) | in tok (comp) |
|---|---|---|---|---|---|---|
| base | 0/100 [0, 4] | 3% | 25/60 [30, 54] | | 5.0 / 2.1 | 12.5k |
| plan | 0/100 [0, 4] | 3% | 19/60 [21, 44] | 1 / 7 (p = 0.07) | 1.0 / 1.0 | 1.5k |
| plan_verify | 0/100 [0, 4] | 3% | 24/60 [29, 53] | 4 / 5 | 3.1 / 1.8 | 7.2k |
| plan_verify_retry | 0/100 [0, 4] | 4% | 28/60 [35, 59] | 9 / 6 (p = 0.61) | 4.5 / 2.2 | 12.5k |
| full | 0/100 [0, 4] | 4% | 23/60 [27, 51] | 4 / 6 | 5.6 / 2.7 | 17.8k |

Atomic per task (of 20): base PickPlace 8, Drawer 11, Microwave 6; plan_verify_retry 7, 12, 9; full 5, 11, 7.
Judge (step verification, composite): "not done" was right 189/196 (plan_verify), 318/330 (retry), 381/391 (full); "done" was wrong 10/12, 15/16, 11/12. Atomic: every "done" after a non-final step was wrong (18/18 plan_verify). The agent catches failures and over-reports success, as in the invalid run. Retries (256 composite, 58 atomic) and recoveries (135) do not convert into stages: the deterministic MSE policy repeats its failure (followups item 14).
Reading: planning, verification, retries, recovery and a final check add 0 to 3 atomic successes of 60 or lose up to 6, none significant; on composites the policy, not the agent, is the limit (3 to 4% of stages in every condition). Plan alone cuts calls 5x and loses 6 atomic successes net (p = 0.07). Not run: other policies, other models, more seeds.

## Nov 29, 18:50. Chain ladders with homing between steps: the seam recovers most of the way on two chains, not on the faucet-to-cabinet chain
- **Question:** the chain ladders (17:30) gave step 2 after a passed step 1 1/64 against 49/108 alone, with the hand 0.44-0.61 m from its start pose at step 2. Does homing the arm between steps (journal 16:00) bring step 2 back to its alone rate? Prediction at 17:30: within 15 points of alone.
- **Method.** New mode `gated_home` in policy/ladder.py: as gated, but before each step after the first the arm is driven to the pooled demo frame-0 pose ("default" in policy/home_poses.json), gripper opened, with the hand-off test's caps (at most 100 motion steps, stop within 1 cm and 0.05 rad, then 5 still steps; policy/homing.py unchanged). Homing steps count against the next step's budget. No homing before step 1. Same checkpoint (fs_mse_sentence_all18 300k), chains, seeds and scenes (46 cab, 30 fix, 32 sink: the summary keeps seeds valid in every cell), CPU day jobs 35108184-86 plus fill-in reruns 35111858-60 for 7 shards that died at asset load (memory, empty PNG, mesh errors; resume by seed), code 7bec682b. Merged CSVs: results/2026-11-29_policy_only_ladder_sentence_all18_300k_{cab,fix,sink}_gated_home.csv. Summary: `python scripts/ladder_summary.py results/parts/ladder_sentence_all18_300k`. Test: tests/test_ladder.py.
- Step 1 is the same as in gated, so it checks run-to-run noise: it agrees on 41/46 cab, 30/30 fix, 32/32 sink scenes (cab step 1 passes 35/46 here against 38/46 gated; CPU rollouts are not bit-identical across jobs, as gated vs alone1 at 17:30).

**Step 2 after a passed step 1** ("alone, same scenes" is step 2 alone on exactly the scenes where step 1 passed in gated_home, which is the paired reference; Wilson 95% intervals)

| chain, step 2 | gated, no homing (17:30) | gated_home | alone, all scenes (17:30) | alone, same scenes | paired lost / gained vs alone | homing cap hits | homing steps, median |
|---|---|---|---|---|---|---|---|
| cab, milk into cabinet | 1/38 = 3% [0, 13] | 10/35 = 29% [16, 45] | 19/46 = 41% [28, 56] | 17/35 = 49% [33, 64] | 10 / 3 | 1/35 | 35 |
| sink, mushroom to plate | 0/12 = 0% [0, 24] | 6/12 = 50% [25, 75] | 14/32 = 44% [28, 61] | 5/12 = 42% [19, 68] | 1 / 2 | 3/12 | 54 |
| fix, open cabinet | 0/14 = 0% [0, 22] | 0/14 = 0% [0, 22] | 16/30 = 53% [36, 70] | 4/14 = 29% [12, 55] | 4 / 0 | 4/14 | 56 |
| pooled | 1/64 = 1.6% [0.3, 8.3] | 16/61 = 26.2% [16.8, 38.4] | 49/108 = 45.4% [36.3, 54.8] | 26/61 = 42.6% [31.0, 55.0] | 15 / 5 (p = 0.04) | 8/61 | 45 |

- **Homing helps a lot, but does not close the gap.** Pooled, step 2 after a pass goes from 1/64 to 16/61 (Fisher p = 4e-5). The seam factor rises from about 0.03 to 0.58 against alone on all scenes (16/61 over 49/108) or 0.62 against alone on the same scenes (16/61 over 26/61); that is near 2610.10810's benchmark mean of 0.55 over one seam. It is still 17 points under alone on the same scenes (paired 15 lost, 5 gained, sign test p = 0.04), so the 17:30 prediction (within 15 points) narrowly failed. Per chain: sink is at its alone rate (6/12 vs 5/12), cab is 20 points under (10/35 vs 17/35, p = 0.09), fix stays at 0/14 (vs 4/14, p = 0.13).
- **Homing cost.** Before step 2 the hand starts 40 cm (cab) to 61 cm (sink, fix) from home, median; homing takes median 45 steps (2.3 s at 20 Hz; cab 35, sink 54, fix 56) and ends 0.5-0.8 cm from home when it does not hit the cap. It hits the 100-motion-step cap in 8 of 61 step-2 homings (cab 1, sink 3, fix 4), all after the faucet step except one, ending 20-31 cm and 15-109 deg off (the faucet leaves the wrist turned, as the Microwave hand-offs at 16:00). Without the capped episodes step 2 is 16/53 = 30% [20, 44]. Before step 3 (16 homings) there are no cap hits (median 21 steps cab, 54 sink). Homing undid the previous step in 2 of 61 cases, both capped (sink 2039 turned the faucet off; cab 2057 closed the cabinet).
- **Step 3 and two seams.** sink step 3 (open cabinet) passes 1/6 after two homed seams (17% [3, 56]; alone 14/32): the first chain in the ladder that completes all three steps (1/32 rung, seed 2046). cab step 3 (drawer) is 0/10, but its alone rate is 0/46 too, so this is not a seam effect.
- **Base position.** The base never moves (under 1.2 cm and 2 deg, 17:30). For cab and sink, step 2 is the base env's own task, so the base is where that task's demos start. For fix, step 2 (open cabinet) runs from a base placed for the sink. A probe of stock RoboCasa resets (20 seeds each, CPU job 35108387, script runs/stock_fixture_offset.py on Bouchet) puts the cabinet 0.60 m ahead and 0.06 m to the side (median; max 0.12 m) at the start of OpenCabinet demos, and the drawer 0.61 m ahead and 0.48 m to the side at the start of OpenDrawer demos. In the fix ladder the step-2 cabinet is 0.61 m ahead, as in the demos, but 0.2-0.6 m to the side in 10 of 30 scenes, and in most of the 14 scenes where step 1 passed (the faucet scenes that pass favour cabinets off to the side). This is why step 2 alone is only 4/14 on those scenes, and part of why it stays at 0/14 after homing. The step-3 drawer is off the demo base pose in both chains that have one: cab 0.51 m ahead and 0.11 m to the side (median; the demos have it beside the robot, 0.48 m), fix 0.78 m to the side. That fits step 3 alone being near 0 there (0/46, 1/30). Fixing these needs navigation, which this test did not add.
- **Means for the system:** run_skill must home the arm between skills. With homing, one seam costs about 40% of the step's success (factor about 0.6), not 97%. What is left comes from three things: homing hitting its cap after the faucet (a larger cap or a joint-space home), the base standing where the previous task left it instead of where the next task's demos start (navigation), and a residual cost on cab (homed to 0.5 cm, 29% against 49% on the same scenes), which homing does not explain. It may come from the arm's joint configuration, which the cameras see and Cartesian homing does not reset; that was not measured.
- **Not run:** a joint-space home or larger cap; repositioning the base for fix step 2 and the drawers; other checkpoints (point formats); more scenes (fix and sink have 12-14 cases per cell, so their intervals are wide).

## Nov 29, 19:35. MEANFLOW LEARNS: R2 (batch 256, warmup 2000, lr held at 1e-4) scores 78/300 at 20k
- **R2 mfx_r2_const 20k, 100 episodes per task, MeanFlow one step, random noise:** OpenDrawer **41/100** (Wilson 95% 32 to 51), TurnOnMicrowave **32/100** (24 to 42), PickPlaceCounterToCabinet 5/100 (2 to 11); pooled 78/300 = 26.0% (21.4 to 31.2). R0 (same settings, no warmup, cosine to 0, 5k): 4/300. run1 (batch 64, cosine, 20k): 0/50 drawer.
- **Checked before believing it:** all 100 rows per task say objective meanflow, nfe 1, z0 random, step 20000, seeds 1000 to 1099 (R0's protocol); successes end at 46 to 60 s of sim time; renders clean (img_rowdiff0 3 to 9). The curve rises steadily: 4, 14, 23 of 150 at 5k, 10k, 15k (50 per task), and the probe improves with it: one-step error 0.875, 0.759, 0.672, **0.496** (mean-action baseline 0.627); open-loop MAE 0.176, 0.150, 0.146, **0.126** (mean action 0.159).
- **For scale (not a clean comparison):** regression sentence at 20k (fs_mse_sentence: left + wrist, shipped quantiles, held-out-50 split, batch 64) 46 / 26 / 43 of 100 (Drawer, Pick, Micro). MeanFlow R2 is level on the drawer, below on the microwave and far below on pick-place.
- **One-demo overfit (OpenDrawer demo 0, left + wrist, batch 64, warmup 2000 + constant lr, open-loop on that demo, random / zero noise):** mfx_of_r2 2k 0.091 / 0.095, 5k **0.048 / 0.062**; mfx_of_r3 (shift4) 2k 0.095 / 0.095, 5k 0.109 / 0.099 (its loss blew up near 5k). Before: overfit1_paper 0.095 at 2k, regression 0.009. With the new schedule MeanFlow now memorizes the demo about twice as well as before, still 5x worse than regression.

## Nov 29, 20:30. Agent alone (William's HexaShell baseline): why it fails
- **Question:** William's agent-alone episodes score 0. Where does the arm end up, what does the model try, and what ends the episode?
- **Data.** His records on Bouchet, read-only, copied without frames to `results/parts/william_baseline/`: pretrain run (CSV `2026-11-27_agent_only_pretrain_n10.csv`, HexaShell 0a2099b, seeds 1000-1009, Qwen3.8-Flash-Next, reasoning high, 8192 tokens per reply, 40 replies) and the first 6 episodes of his target run (job 35105082). Script `scripts/hexashell_agent_alone_analysis.py`. Write-up: `docs/hexashell_agent_alone_failures.md`.
- **Result.** Pretrain OpenDrawer 0/10 [0, 28], PickPlace 0/10 [0, 28], TurnOnMicrowave invalid (all 10 ended `gateway_error`, endpoint 502; rerun pending). Target OpenDrawer 0/6 [0, 39]. Means per pretrain episode: 764 s wall (94% model time), 38.4 LLM calls, 782k input and 89k output tokens.
- **What ends it:** the 40-reply limit, in 20 of 26 valid episodes (2 more stop on a reply with no tool call after the 8192-token cap), with 57 to 592 steps left. 1 episode used all 750 steps; 3 called `finish` with `no_budget`.
- **What it does:** per episode 6 executed `goto` against 34 (OpenDrawer) to 63 (PickPlace) dry runs, of which 39 to 61% are unreachable; 140 to 1197 `to_world` pixel lifts (plane fits over pixel grids); 6 to 13 base drives, 1 to 4 blocked. Small code errors (`Mask#5` as a Python name, refused imports) in 8 of 10 episodes. One episode probed `robot._call('list_objects')` and six other names for scene truth; all refused.
- **Where the arm ends up** (to the model's own measured target; no simulator truth in his records): OpenDrawer closest approach median 16 cm pretrain, 33 cm target; within 2 to 2.3 cm in 3 of 10, where the gripper closed empty. No OpenDrawer episode ever held the handle (0/16). PickPlace closest median 1.9 cm, object held in 7 of 10, never placed: the shelf (z about 1.4 to 1.5) is at the edge of reach, objects slipped in 2.
- **Means for the system:** the agent's budget is replies, not steps, and it spends them on contact the policy does well (policy alone on the same pretrain seeds 4/10 and 3/10; on target seeds 1000-1009 via eval.py 8/10 and 4/10). Agent plus policy should hand over early. Target three-way table with homing: followups item 22.
- **Not run:** Microwave (his rerun), target PickPlace and Microwave (his job is running), looking at frames, checking that the measured drawer was the right one.

## Nov 29, 20:15. Homing inside HexaShell, fresh seeds: no measurable effect (followups item 19)
- **Question:** in condition (c) with prompt v3 (skill first), does homing the arm before each run_skill call (`SKILL_HOME=1`) raise success on seeds no prompt was tuned on?
- **Run.** v3 vs v3 + home, pretrain split, seeds 1010-1019, 3 smoke tasks, Qwen3.8-Flash-Next (ycrc-llm, reasoning high, 8192 tokens, 40 replies), 18-task sentence policy 300k on CPU (float64), CPU nodes with SAM 3 on the CPU. Jobs v3 35086723-5, 35093708/10/12; v3+home 35089458-60, 35093709/11/13 (setup in the entry "Nov 29, 16:00. Home the arm before handing over").
- **Result.** v3 3/30 [3, 26] (OpenDrawer 2/10, PickPlace 0/10, Microwave 1/10); v3 + home 7/30 [12, 41] (2/10, 3/10, 2/10). Paired by seed 1 lost, 5 gained, exact McNemar p = 0.22. LLM calls 24.6 vs 19.9, prompt tokens 449k vs 339k per episode. Table: docs/system_benchmark.md, "(c) prompt v3 with and without homing".
- **Why it is not a homing effect.** 21 of 22 homings ran at the start (5 to 9 steps, from 0.7 to 2.8 cm off the home pose). Only PickPlace 1017 handed over off-path (step 462, 31 cm and 19 deg off); homing took 31 steps and the policy succeeded. Of the other 4 gained seeds, 2 (PickPlace 1012, 1015) come from the agent calling run_skill at step 0 where plain v3 never called it, and 2 (Microwave 1011, 1015) were pressed by hand with no run_skill call. The agent's run-to-run choices dominate.
- **Also.** v3 on fresh seeds (3/30) is below v3 on its tuning seeds (7/30): prompt v3's edge over v2 there was partly seed-tuned.
- **Means for the system:** homing stays on (it costs about 0.3 s at step 0 and saved the one real off-path hand-off), but 30 episodes per arm cannot show a few-point effect when the agent's choice to call the skill varies this much. Next comparisons should script the hand-off (as in the no-LLM hand-off test) or run far more seeds.
- **Not run:** policy alone through HexaShell on seeds 1010-1019; any A40 run of these seeds (seconds are CPU seconds).
- CSVs: `results/2026-11-29_agent_plus_policy_pretrain_prompt_v3{,_home}_s1010.csv`.

## Nov 29, 20:55. Target three-way, homing on: policy alone through HexaShell 18/30 (followups item 22, partial)
- **Question:** on William's target seeds (1000-1009, 3 smoke tasks), what does each condition score? This entry has (b); (a) and (c) are running.
- **Prep.** `SPLIT=pretrain|target` in our three HexaShell bench scripts; the target-split patch applied to `HexaShell_bench` (check passed, no jobs of ours running); agent jobs hold one ycrc slot each; policy alone homes the arm only on the call at step 0 (`SKILL_HOME=start`, new bridge mode). Scene check: OpenDrawer 1000 is layout 3 / style 3, "Open the right drawer.", in his record and both of ours.
- **(b) result** (jobs 35121747, 35122070-2, CPU): OpenDrawer 9/10 [60, 98], PickPlace 4/10 [17, 69], Microwave 5/10 [24, 76], all 18/30 [42, 75], 62 s per episode. eval.py on the same seeds (GPU, no homing) 16/30; same outcome on 26 of 30 seeds. On the pretrain split the same path scored 7/30, so the kitchens explain most of that drop.
- **(a) so far:** William's target OpenDrawer 0/7 [0, 35], 37.7 LLM calls, 756k / 100k tokens, 1349 s (A40) per episode; job 35105082 running.
- **(c) running:** v2 + home 35121748, 35122073-5; v3 + home 35122076-8 (CPU; 7 agent jobs share 4 llm slots).
- **Not run yet:** (c) results, his PickPlace and Microwave; A40 seconds for our rows.
- CSV: `results/2026-11-29_policy_only_hexashell_target_target_sentence_all18_300k_home.csv`.

## Nov 29, 20:43. Varied start states: MimicGen exists but does not vary the arm's start; composite segments do (standing orders, multi-step task 2)
- **Question:** Adi: train on varied start states (composite segments plus MimicGen if RoboCasa has it), so the policy works from the states it reaches in a chain, not only after homing. The ladder seam (step 2 after a passed step 1, 1/64 without homing, journal 17:30) starts with the hand 40-61 cm from home.
- **What RoboCasa v1.0.1 has** (registry, download script, Box links; docs/varied_starts.md): MimicGen datasets (source `mg`) only in the pretrain split, for 17 of our 18 atomic tasks (not NavigateKitchen), none for composites, none in the target split. 10000 demos per task (OpenCabinet 5000), 2.9-11.4 GB tars, 106.9 GB total. LeRobot v2.0 with the same state, action and cameras, no saved simulator states. `mg_5x5` and `mg_5x1` variants are in the registry but have no download link.
- **Start-state spread** (scripts/start_spread.py, distance of the first frame's gripper pose from the pooled demo home pose): CloseToasterOvenDoor target human 505 demos median 1.3 cm (p90 2.3), 2.5 deg; MimicGen first 300 demos median 1.3 cm (p90 2.3), 2.6 deg: **MimicGen starts every demo from the reset pose**; it varies objects and fixtures, not the arm. DeliverStraw composite segments (episodes 20+): median 41.4 cm (p90 65.4), 29.5 deg, 50% over 40 cm: **composite segments cover the seam range**. Trimming atomic demos adds nothing for a memoryless policy (every frame is already a training input; 81% of OpenDrawer frames have the hand over 40 cm from home). What the seam adds is the combination of a far hand, an untouched scene and a new sentence, which only composite segments supply.
- **Runs, one change each:** (a) composite segments = compft_sentence_all18_60k_segstats (running, job 35118016); (b) + MimicGen = vs_mg_sentence_all18_60k (compft's arguments plus `--mg-tasks` 17 tasks, first 500 demos each). Download array 35124284 (17 tasks, about 120 MB/s), frames 35124964 (aftercorr, left + wrist), then job 35124965 writes runs/start_spread_mg.json for all 17 tasks and 16 composites and appends the pool S line to runs/queue.txt (only if every MimicGen table loads).
- **Scoring without homing:** policy/slurm/multistep_score.sh: ladders gated + step 2 alone on cab, sink, fix, seeds 2000-2094 (as the 300k run), and 18-task hand-off start + agent (last 25 demos). For compft, job 35125034 waits for ckpt_0060000.pt and submits it; watcher block 2e does the same for compft_* and vs_* (plus the 5 composites for vs_*) once the watcher is restarted (my restart was not allowed; it needs Adi or a session with that permission).
- **Prediction (stated before results):** compft lifts step 2 after a passed step 1 without homing from 1/64 to at least 8/64, still under the homed 16/61; vs_mg adds no more than 3 points on the ladder over compft (MimicGen adds no seam-like starts) and may add 1-3 points on the 18 atomic tasks.
- **Not run:** any training result; the full 17-task spread table (job 35124965); MimicGen instruction check for the pick-place tasks (target has 106 object-specific sentences for PickPlaceCounterToCabinet; MimicGen's must be checked when its tasks.jsonl lands); self-collected seam data (docs/varied_starts.md, "Next").

## Nov 29, 21:20. Seam: arm joints do not matter; placing the base closes the seam (oracle) (followups item 21)
- **Question:** after Cartesian homing, step 2 after a passed step 1 was 16/61 vs 26/61 alone. Is the rest the arm's joint configuration, or the base position relative to the next fixture?
- **Run:** 18-task sentence policy 300k, chains cab / fix / sink, seeds 2000-2094 (scenes 46 / 20 / 32; fix lost scenes to load errors), CPU day jobs: probe 35115799 (demo median joints, stock fixture offsets: `policy/ladder_starts.json`), array 35115913_[0-8]. Modes: gated_home rerun with joint logging; `gated_home_joint` (home to the demo median joints, cap 200); `gated_home_base_oracle` (ORACLE: base driven with nav_controller to put the next fixture at its stock-reset median offset, using the simulator's fixture pose; then home again). Code by the seam helper (ef04c4e0, a7da04a7, 31528abb).
- **Pooled result, step 2 given step 1 passed:** no reset 1/56 = 2% [0, 9]; Cartesian home 18/56 = 32% [21, 45]; joint home 16/52 = 31% [20, 44]; home + oracle base 24/58 = 41% [30, 54], equal to step 2 alone on the same scenes 24/58 (paired 8 lost / 8 gained). **All 3 steps:** 0/98, 1/98, 1/98, **8/98 = 8% [4, 15]**. Step 3 given step 2 passed: 1/18 Cartesian vs **8/24 = 33% [18, 53]** oracle base (step 3 alone on those scenes 1/24: the drawers sit far off their demo offset, so step 3 even fails alone unless the base moves).
- **Joints are not the cause:** Cartesian homing already leaves the arm 0.04 to 0.05 rad (median) from the demo start joints, about the spread of stock resets (0.05). Joint homing gets 0.03 and changes nothing (16/52 vs 18/56).
- **Base is:** with the oracle base, cab step 3 goes 0/10 to 7/13 and cab all-3 0/46 to 7/46. The fix chain's step 2 (cabinet 0.43 to 0.51 m to the side after homing) goes 0/6 to 3/5 (small n).
- **Means for the system:** at a seam the system needs (1) the arm near its demo start (homing, about 45 steps), and (2) the base placed so the next fixture sits where the demos have it. (2) is a navigation problem: the agent must give a base goal (fixture position and facing) from images, then the nav controller drives (100/100 given a goal pose, earlier). Next: the same mode with a base goal from perception, not the simulator (pointer or depth on the fixture), and training the policy on varied starts so homing becomes a fallback (Adi's order).
- **Not run:** a non-oracle base goal; point-format checkpoints; more scenes (fix n is small).
- CSVs: `results/2026-11-29_policy_only_ladder_sentence_all18_300k_jb_{cab,fix,sink}_{gated_home,gated_home_joint,gated_home_base_oracle}.csv`.

## Nov 29, 21:40. Why composite episodes fail: 30 episodes classified by first failure (STANDING_ORDERS multi-step task 1)
- **What:** fs_mse_sentence_all18 300k, policy alone, horizon budget, composite demo scenes 0, 3, 6, 9, 12, 15 of DeliverStraw, StackBowlsCabinet, KettleBoiling, WashLettuce, PrepareCoffee (every third scene, fixed before looking; all 30 failed originally). Rerun through `policy.composite.run_chain` with a per-step trace hook (scripts/composite_failure_trace.py; hand, base, fingers, objects, grasp flags, fixture joints, frames); all 30 reproduce the original stage flags. Demo states traced the same way. Fixed taxonomy and rules in scripts/composite_failure_classify.py and docs/composite_failures.md. CPU day jobs 35124296, 35124754, 35126664, 35125066.
- **Result (95% Wilson):** never reaches the target 17/30 (57% [39, 73]: Kettle 6, Coffee 6, WashLettuce 5); navigation inside a step 6/30 (20% [10, 37]: all DeliverStraw, the demo backs the base 0.4-0.6 m during "open the drawer", the policy moves it 0-1 cm because atomic OpenDrawer statistics kill the base dims); seam pose 3/30 (StackBowls 2 while carrying the bowl, WashLettuce 1); grasp without lift or drop 3/30 (StackBowls); wrong bowl 1/30 ("smaller" vs "larger"). None: partial actuation, done-then-undone, wrong fixture, init errors.
- 26/30 fail at step 1, which starts from the demo's own state with the hand 0.1-3.8 cm from the atomic demos' start. The target's position relative to the robot is outside the matching atomic task's range in 21/30 (70% [52, 83]): drawer 0.15-0.27 m away (atomic 0.47-0.73), mug inside a cabinet 0.5 m away (atomic on the counter, 0.21-0.36), kettle at normal distance but in a direction no atomic demo uses. WashLettuce is the exception: faucet in range, hand stops 6-14 cm short in 5/5 (atomic faucet rate 44-50%); the subtask wording differs from training, untested.
- **Agent plus policy (100 full-system sentence episodes, CSV logs):** the policy fails a reasonable step it was given in 93/100; off-plan first skill 7/100 [3, 14].
- **Means:** at most 16/30 (53% [36, 70]) are fixable by training on varied starts, and the variation that matters is the target's placement relative to the robot and object-in-hand starts (composite subtask segments with per-subtask statistics), not arm pose; 6/30 need base motion (agent navigation, or live base dims); homing applies to at most 1/30. Labels: results/2026-11-29_composite_failure_labels.csv.
- **Not run:** agent runs with traces; points checkpoints; the composite fine-tune on the same 30 (next); WashLettuce with atomic wording.

## Nov 29, 22:25. Framing test 3: masking everything but the target object and fixture (step 1 done, step 2 training; followups 28)
TABLE: new-kitchen generalization (agent-side fixes).
- **Question.** If the policy sees only the robot, the target object and the target fixture (every other pixel gray), does the new-kitchen gap close? Gap = target 81/150 vs all_new 38/150 for the 18-task sentence policy at 300k.
- **Method.** `policy.eval --mask oracle|sam3` (policy/masking.py, commit da7702c2): per policy call, the left and wrist images keep robot + target pixels (dilated 2 px), the rest becomes gray 128. Oracle = MuJoCo geom segmentation of the target object (`obj`) and the task's fixture (TASK_TARGETS), a LABELLED upper bound. Perception = SAM 3 on CPU (policy/sam3_worker.py, 17 s per 256 image at 16 threads, 1008 res), prompted with the object and fixture words parsed from the sentence ("honey bottle", "cabinet"; "drawer"; "microwave"), every 4 policy calls; the wrist mask is the left-camera mask carried through depth (wrist pixels within 2 cm of a masked 3D point). In both modes the robot's own pixels come from rendering its body at its measured joints (the self-model a real arm gets from its URDF). Same 3 smoke tasks x 50 episodes, seeds 1000-1049, CPU day jobs; plain rerun on the same scene sets in the same code.

**Step 1: test-time masks, no retraining (fs_mse_sentence_all18 300k)**

| condition | scenes | drawer | pick-place | microwave | pooled [95% CI] | recovery (low end all_new) | recovery (low end new_style) |
|---|---|---|---|---|---|---|---|
| plain | target | 33/50 | 22/50 | 26/50 | 81/150 = 54% [46, 62] | 1.00 | 1.00 |
| plain | new_style | 23/50 | 13/50 | 10/50 | 46/150 = 31% [24, 38] | 0.19 | 0.00 |
| plain | all_new | 22/50 | 13/50 | 3/50 | 38/150 = 25% [19, 33] | 0.00 | -0.23 |
| oracle mask | target | 4/50 | 2/50 | 5/50 | 11/150 = 7% [4, 13] | -0.63 | -1.00 |
| oracle mask | new_style | 6/50 | 1/50 | 2/50 | 9/150 = 6% [3, 11] | -0.67 | -1.06 |
| oracle mask | all_new | 5/50 | 3/50 | 1/50 | 9/150 = 6% [3, 11] | -0.67 | -1.06 |
| SAM 3 mask (perception) | target | 11/50 | 0/50 | 11/50 | 22/150 = 15% [10, 21] | -0.37 | -0.69 |

- The plain reruns reproduce the earlier cells (target 81/150 exactly; all_new 38/150, equal to the A1d number on a different scene list; new_style 46 vs 51/150 earlier, inside the noise).
- **Masking without retraining breaks the policy everywhere**, as expected for a policy that never saw a gray image: 9 to 11 of 150 on every scene set. Because the masked image is the same kind of image in every kitchen, the three masked rows are equal; masking removes the kitchen dependence but also most of the skill. An oracle mask bounds any perception mask, so the SAM 3 cells on new_style and all_new for this policy were cancelled (decisions_log 21:55); SAM 3 on target runs as the mask-quality check (IoU vs oracle, logged per episode).
- **SAM 3 masks on target (perception; mask quality against the oracle mask, mean over policy calls):** IoU 0.46 drawer, 0.24 pick-place, 0.85 microwave; the fixture is found in 99-100% of SAM 3 calls, the pick-place object in 56% (small objects at 256 px). SAM 3 masks beat oracle masks here (22 vs 11 of 150; drawer 11 vs 4, microwave 11 vs 5) because they keep more of the scene (every drawer in the row, whole cabinet fronts: 25-38% of pixels kept vs 10-25% for oracle), which is closer to the images the policy trained on. Pick-place is 0/50 with SAM 3 masks: when the object is missed, the policy sees no object.
**Step 2: masked fine-tune (mask_ft_sentence_all18_30k, ckpt 30000; recovery against the 300k plain rows: target 81, all_new 38, new_style 46)**

| condition | scenes | drawer | pick-place | microwave | pooled [95% CI] | recovery (low end all_new) | recovery (low end new_style) |
|---|---|---|---|---|---|---|---|
| plain (no mask) | target | 37/50 | 22/50 | 28/50 | 87/150 = 58% [50, 66] | 1.14 | 1.17 |
| plain (no mask) | new_style | 28/50 | 17/50 | 12/50 | 57/150 = 38% [31, 46] | 0.44 | 0.31 |
| plain (no mask) | all_new | 21/50 | 17/50 | 0/50 | 38/150 = 25% [19, 33] | 0.00 | -0.23 |
| oracle mask | target | 38/50 | 25/50 | 19/50 | 82/150 = 55% [47, 62] | 1.02 | 1.03 |
| oracle mask | new_style | 24/50 | 26/50 | 6/50 | 56/150 = 37% [30, 45] | 0.42 | 0.29 |
| oracle mask | all_new | 25/50 | 22/50 | 7/50 | 54/150 = 36% [29, 44] | 0.37 | 0.23 |

- Paired by seed (episodes gained / lost, sign test): on all_new, oracle-masked fine-tune vs 300k plain 24/8 (p = 0.007), vs the same fine-tune unmasked 25/9 (p = 0.009). On new_style the mask adds nothing over the fine-tune itself (oracle 56 vs plain 57, 20/21); the fine-tune alone gains there (57 vs 46, 20/9, p = 0.06). On target the masked policy keeps its success (82 vs 81).
- **Confound:** 30k more steps at a fresh cosine schedule also help unmasked images (target 87 vs 81, new_style 57 vs 46; cf. the low-lr refresh surprise, followups 18). The clean control is the same fine-tune without masks; it was not run (refresh runs are out of the priority split). The all_new gain is measured against the fine-tune's own unmasked row, so it is not this confound.
- **Step 2 (perception masks).** `mask_ft_sentence_all18_30k`: fine-tune 30k steps from the 300k checkpoint on all 18 tasks, demos 0-249 of each task masked with simulator segmentation (training kitchens only; policy/mask_render.py, 4500 demos, `$SCR/masks`), demos 250+ unmasked, so about half the frames are masked. GPU job 35132651. Waiter 35136511 submits sam3, oracle and plain evaluations of ckpt 30000 on target / new_style / all_new (NOTE mask_<cond>_<scenes>_maskft_30k). Prediction: the oracle-masked fine-tune scores the same on all three scene sets (masked images look alike), between 40 and 60% of its unmasked target score; SAM 3 masks 5 to 15 points below oracle.
- **Not run:** blur fill; masking the robot; masks that keep the target's surroundings (counter under the object); a second training seed. NavigateKitchen training frames keep only the robot (its target is often out of view), so its masked frames carry no scene; not evaluated here.

## Nov 29, 22:40. Two-step chains: no reset, reset only when the seed ensemble disagrees, always reset (STANDING_ORDERS multi-step task 3; followups item 23)
- **Question:** between two chained skills, does a reset (homing) triggered only when the policy is unsure do as well as always resetting, and does the policy's own uncertainty predict whether step 2 fails? Reset is a fallback here, not the solution.
- **Uncertainty signal.** Three training seeds of the 18-task sentence policy at 300k (fs_mse_sentence_all18 = the acting policy, as in every earlier ladder; _seed1; _seed2, finished 21:12). At the start of each step all three predict a 16-step action chunk on the same observation with that step's sentence; disagreement = mean over the 3 pairs of the RMS difference, in the acting checkpoint's normalized action units, constant dimensions dropped (policy/ladder.py `Ensemble`, `--ens`). Measured once per step start; not every N steps.
- **Reset** = gated_home's Cartesian homing (pooled demo frame-0 pose, cap 100 motion steps, steps count against step 2's budget). Item 21 showed the joint home is no better (16/52 vs 18/56), so Cartesian.
- **Threshold, stated before the test:** per chain, the 90th percentile of the step-2 disagreement at clean starts (alone2: robot at its start pose, step 1's effect set by privileged reset), on calibration seeds 5000+ (not the test seeds). CPU jobs 35130097-99. Result: cab 0.134, fix 0.192, sink 0.127 (policy/ladder_unsure_thr.json).
- **Calibration (seeds 5000+):** clean-start disagreement median 0.088 cab, 0.145 fix, 0.089 sink (60, 46, 46 scenes); right after a passed step 1 0.269, 0.630, 0.631 (52, 23, 28). The two sets do not overlap: AUROC 1.00 in every chain, and every post-step-1 state (103/103) is above its threshold. So the rule predicts (b) resets every time.
- **Test:** same checkpoint, chains and scenes as the 18:50 gated_home run (seeds in policy/ladder_test_seeds.json: 46 cab, 30 fix, 32 sink), `--n-steps 2`, CPU jobs 35130100 (a, c, alone2) and 35134507 (b), code e096165f. All three rerun with the ensemble attached (needed to log disagreement without a reset); the extra predictions do not touch the simulator. Summary: `python scripts/ladder_unsure_summary.py test results/parts/ladder_unsure_sentence_all18_300k`. CSVs: results/2026-11-29_policy_only_ladder_unsure_sentence_all18_300k_<chain>_<mode>.csv (12) and ..._unsure_calib_..._<chain>_{gated,alone2}.csv (6).

**Pooled over the 3 chains (108 scenes; Wilson 95% intervals)**

| | (a) no reset | (b) reset if unsure | (c) always reset |
|---|---|---|---|
| step 1 | 64/108 = 59% [50, 68] | 62/108 = 57% [48, 66] | 61/108 = 56% [47, 66] |
| step 2 after a passed step 1 | 0/64 = 0% [0, 6] | 20/62 = 32% [22, 45] | 16/61 = 26% [17, 38] |
| step 2 alone, same scenes as those passes | 28/64 = 44% | 25/62 = 40% | 27/61 = 44% |
| full 2-step completion | 0/108 = 0% [0, 3] | 20/108 = 19% [12, 27] | 16/108 = 15% [9, 23] |
| reset rate at step-2 starts | 0/64 | 62/62 = 100% [94, 100] | 61/61 = 100% |
| reset steps per step-2 start, mean (median) | 0 | 47.9 (45) | 50.0 (45) |
| disagreement before reset, median | 0.37 | 0.33 | 0.36 |
| disagreement after reset, median | - | 0.20 | 0.19 |
| AUROC, disagreement before reset, for step-2 failure | undefined (0 passes) | 0.55 (42 fail, 20 pass) | 0.60 (45, 16) |
| AUROC, disagreement after reset, for step-2 failure | - | 0.67 | 0.75 |

Step 2 alone on all 108 scenes: 49/108 = 45% [36, 55]. Clean-start disagreement median 0.095 (108) vs 0.352 right after step 1 (187, a/b/c pooled): AUROC 0.99.

**Per chain, step 2 after a passed step 1 / full completion**

| chain | (a) | (b) | (c) | step 2 alone, all scenes |
|---|---|---|---|---|
| cab | 0/35 / 0/46 | 13/38 = 34% [21, 50] / 13/46 = 28% [17, 43] | 10/35 = 29% [16, 45] / 10/46 = 22% [12, 36] | 19/46 = 41% |
| fix | 0/14 / 0/30 | 1/12 = 8% [2, 35] / 1/30 = 3% [1, 17] | 0/14 / 0/30 | 16/30 = 53% |
| sink | 0/15 / 0/32 | 6/12 = 50% [25, 75] / 6/32 = 19% [9, 35] | 6/12 = 50% [25, 75] / 6/32 = 19% [9, 35] | 14/32 = 44% |

- **(b) is (c).** The rule fired at all 62 step-2 starts, so (b) did exactly what (c) does. Its 20 vs 16 full completions (paired by scene 4 gained, 1 lost, p = 0.38) is run-to-run noise: CPU rollouts are not bit-identical across jobs (cab step 1 passed 38 times in b, 35 in c; sink b and c are identical row for row). (c) reproduces the 18:50 run exactly (10/35, 0/14, 6/12).
- **Without a reset step 2 never works:** 0/64 after a passed step 1 (the 17:30 run had 1/64). Reset is worth 16 to 20 full completions out of 108 (b vs a: 16 gained, 0 lost, p < 0.001).
- **What disagreement tells:** it is a near-perfect detector of "this is not a demo-like start" (clean 0.10 vs post-step-1 0.35, AUROC 0.99 on test seeds, 1.00 on calibration), but in the post-step-1 states every case is far off, so a gate has nothing to skip. Before the reset it barely ranks which step-2 attempts will fail (AUROC 0.55 to 0.60). After the reset it ranks better (0.67 to 0.75): homing halves the disagreement (0.35 to 0.20) but leaves it at twice the clean level, and the attempts still above it fail more. This matches 21:20 (base placement, not the arm, is what is left): homing fixes the arm, the remaining disagreement is the scene seen from the wrong place.
- **Means for the system:** with this policy a disagreement-gated reset saves nothing on two-step chains, because the post-skill state is always out of distribution; always home between skills (cost about 48 steps, 2.4 s). The disagreement after homing is a usable "still unsure" signal (AUROC 0.75 in c) for the agent: e.g. re-place the base or hand back before spending step 2's budget. The real fix stays a policy that works from the states it reaches (varied-start training, STANDING_ORDERS task 2).
- **Not run:** disagreement every N steps within a step (only at step starts); a gate after the reset (re-place or hand back when still unsure); joint homing in this comparison; other checkpoints; more scenes (fix and sink have 12-15 step-2 cases per cell).

## Nov 29, 23:15. Framing test 1: pick the start the seed ensemble agrees on most (base pose, arm pose, phrasing) before calling the policy (followups item 27)
TABLE THIS FILLS: new-kitchen generalization (agent-side fixes).
- **Question:** without retraining, can the agent bring a new kitchen into the policy's training zone by trying a few candidate starts and keeping the one where the three training seeds of the policy agree most? Compared against a random pick from the same candidates (same physical tour), and no search.
- **Run.** policy/presearch.py (code f45ae9e4), job array 35132580, CPU day, 54 cells x 50 episodes, all 2700 rows present, no tracebacks. Acting policy fs_mse_sentence_all18 300k (seed 0); members _seed1 and _seed2 300k. Disagreement = policy.ladder.ens_disagreement (mean pairwise RMS of the three 16-step chunks, normalized units). 3 smoke tasks x seeds 1000-1049; scenes `RUA_SCENES=all_new` (layouts and styles 11-60, pretrain objects) and target. Candidates: phrase = the task sentence + 4 drawn per episode from the paraphrase templates, name swaps and the canonicalizer's training sentence (scored on the start image, no motion); base = start, 10 cm left, right, back, yaw +-8 deg (driven there by own odometry, then to the pick); arm = gripper at reset, demo home pose, home +5 cm up, +-4 cm sideways; combo = phrase, then base, then arm. Before a motion tour the robot holds 15 steps with the gripper commanded open and the start is scored there (the smoke run showed the 4 cm reset finger opening cannot be returned to; untouched start 0.10 vs the same base pose after a tour 0.33). Every tour step comes off the horizon. Agent inputs only: images, proprioception (odometry) and the sentence; no simulator state and no lookahead.
- **Baseline check.** The plain all_new cell reproduces the A1d pretrain-split run (35072952) episode for episode (same layout and style ids, outcome and step count in 150/150): `RUA_SCENES=all_new` and `RUA_SPLIT=pretrain` draw the same kitchens for these seeds, so the journal's 38/150 was already this scene set. Target plain here is 84/150 against 81/150 in the Nov 28 run (older code b180b55; 127/150 episodes have the same outcome); the gap uses this run's 84.

| scenes | arm | drawer | pick | micro | pooled [95% CI] | recovery of gap | search steps (median) |
|---|---|---|---|---|---|---|---|
| all_new | plain (no search) | 22/50 | 13/50 | 3/50 | 38/150 = 25% [19, 33] | 0 | 0 |
| all_new | phrase, lowest disagreement | 15/50 | 14/50 | 1/50 | 30/150 = 20% [14, 27] | -0.17 | 0 |
| all_new | phrase, random | 7/50 | 19/50 | 2/50 | 28/150 = 19% [13, 26] | -0.22 | 0 |
| all_new | base, lowest | 22/50 | 10/50 | 3/50 | 35/150 = 23% [17, 31] | -0.07 | 178 |
| all_new | base, random | 21/50 | 12/50 | 2/50 | 35/150 = 23% [17, 31] | -0.07 | 182 |
| all_new | arm, lowest | 23/50 | 13/50 | 4/50 | 40/150 = 27% [20, 34] | +0.04 | 61 |
| all_new | arm, random | 23/50 | 14/50 | 5/50 | 42/150 = 28% [21, 36] | +0.09 | 60 |
| all_new | combo, lowest | 15/50 | 12/50 | 3/50 | 30/150 = 20% [14, 27] | -0.17 | 224 |
| all_new | combo, random | 3/50 | 10/50 | 0/50 | 13/150 = 9% [5, 14] | -0.54 | 226 |
| target | plain | 36/50 | 22/50 | 26/50 | 84/150 = 56% [48, 64] | | 0 |
| target | phrase, lowest / random | 29 / 8 | 24 / 21 | 17 / 13 | 70/150 = 47% [39, 55] / 42/150 = 28% [21, 36] | | 0 |
| target | base, lowest / random | 38 / 34 | 21 / 21 | 20 / 19 | 79/150 = 53% [45, 60] / 74/150 = 49% [41, 57] | | 176 / 182 |
| target | arm, lowest / random | 39 / 42 | 20 / 21 | 26 / 25 | 85/150 = 57% [49, 64] / 88/150 = 59% [51, 66] | | 60 |
| target | combo, lowest / random | 30 / 8 | 17 / 14 | 11 / 11 | 58/150 = 39% [31, 47] / 33/150 = 22% [16, 29] | | 223 / 226 |

Recovery = (score - 38/150) / (84/150 - 38/150).
- **Lowest disagreement vs random (paired by seed, gained/lost):** clearly better where the candidates include bad ones: phrase on target +39/-11 (sign test p = 0.0001), combo on target +40/-15 (p = 0.001), combo on all_new +19/-2 (p = 0.0002). No difference for base (+14/-14 all_new, +20/-15 target) or arm (+12/-14, +13/-16).
- **Lowest disagreement vs no search:** never better. Phrase all_new +3/-11 (p = 0.06), phrase target +9/-23 (p = 0.02), combo target +15/-41 (p = 0.0007), arm all_new +16/-14, base all_new +12/-15. The best arm, arm search, recovers +0.04 (lowest) and +0.09 (random) of the gap, both inside the noise (40 and 42 vs 38 of 150).
- **Does disagreement predict failure?** At the stock start (dis0, plain cells): AUROC 0.71 on all_new (median 0.121 successes, 0.164 failures), 0.52 on target. Per task, both scene sets pooled: drawer 0.65, pick 0.59, microwave 0.59. Median dis0 is higher in new kitchens (0.152) than target (0.113). So it flags new-kitchen trouble, weakly, but within a kitchen it barely sorts outcomes.
- **Why picking by it does not help:** the paraphrases the ensemble likes least are the ones it was not trained on, so lowest disagreement mostly keeps the original sentence (changed in 81/150 all_new, 63/150 target), and every other phrasing loses (the training sentence is the in-distribution one; random paraphrase costs 14 to 42 points). For motion, the policy hands over with higher disagreement than at the tour start (median -0.24 to -0.47 relative), because moving and returning leaves small offsets (base within 0.5 cm, but robot-mounted cameras shift 3 to 7 grey levels per pixel), and the tour spends 60 (arm) to 180 (base) steps of a 450 to 750 step horizon. Base and arm candidates that are 4 to 10 cm from the start all look about equally out of distribution to the ensemble, so the pick is close to random.
- **Means:** test 1 is negative. The ensemble's agreement is a fair alarm for a new kitchen (AUROC 0.71) but not a usable objective for choosing among nearby starts or phrasings: no arm recovers any of the all-new gap (best +0.09, not significant), and phrase search only avoids part of the damage a random paraphrase does. Keep the exact training sentence; do not tour the base. Disagreement may still be useful as a gate (hand back or ask for help), as in the unsure-reset chains.
- **Not run:** larger offsets (30 cm or more, which test 2's demo-offset placement covers), more than 5-6 candidates, other policies (point-map formats), more seeds, the target-plain rerun through eval.py with this commit.
- CSVs: results/2026-11-29_presearch_{all_new,target}_{plain,phrase_min,phrase_rand,base_min,base_rand,arm_min,arm_rand,combo_min,combo_rand}.csv; table `python scripts/presearch_summary.py results/parts/presearch_sentence_all18_300k`.

## Nov 29, 22:50. Seam with a seen base goal: perception reaches the cabinets, not the drawers; 0/98 chains (followups item 26)
- **Question:** the oracle base placement (21:20) closed the seam: step 2 given step 1 24/58, all 3 steps 8/98. Can the robot get the same base goal from its own images, depth and odometry plus the sentence?
- **Method.** Ladder mode `gated_home_base_seen` (policy/base_seen.py, policy/ladder.py; tests/test_base_seen.py). Before an OpenCabinet or OpenDrawer step: Cartesian home; pointer_v1 reads the step's sentence on the left, right and wrist images (gate: visibility >= 0.5); the pixel is lifted with depth and camera pose to 3D; the fixture's facing is the most face-on near-vertical RANSAC plane 3-20 cm around the point, pooled from the side cameras that see it unoccluded; the base goal puts that point at its median offset measured the same way at stock resets (calibration jobs 35127977, 35130292, 35131885, 35132920, seeds 3000-3019, policy/ladder_seen_offsets.json; cabinet one cluster, drawer one per side). Not in view: turn in place +-45, +-90, +-135 deg (80 steps each) and look again. Drive with nav_controller (odometry only), look once more, correct if the goal moved > 5 cm or 5 deg, home again; the drawer sentence names the side the drawer is seen on. The oracle goal is computed alongside for grading only. All drive steps count against the step's budget. Same checkpoint (fs_mse_sentence_all18 300k), chains, seeds 2000-2094 and scenes (46 cab, 20 fix, 32 sink) as 21:20; CPU jobs 35130796 and fill-in 35135627 (asset-load out-of-memory / empty PNG on 4 sink and 1 cab shards; resume by seed). Code 212bbaf7 to the pick-place anchor commit; same core path for the ladder throughout.
- **Calibration (stock resets, target kitchens):** seen handle 1.1-2.9 cm from the simulator handle in 36/40 resets (one 9 cm, one 28 cm cabinet; one drawer on the wrong side, 100 cm); facing within about 10 deg of the fixture's in 37/40 after two fixes (a single-camera largest-plane fit picked side panels on single-door cabinets: 3/11). Microwave button 0.3-1.2 cm. Two findings on the way: pointer confidence vis x peak is 0.1-0.2 everywhere (the gate uses visibility alone); policy/ladder_starts.json's fixture offsets are the same in all 20 resets (drawer always 0.63 m ahead, 0.47 m left), while the seen drawers at the same seeds sit on both sides (13 right, 7 left): the oracle always drove the drawer to the robot's left.

**Pooled over the 3 chains (98 scenes; Wilson 95%)**

| mode | step 2 given step 1 passed | step 3 given step 2 passed | all 3 steps |
|---|---|---|---|
| Cartesian home (gated_home) | 18/56 = 32% [21, 45] | 1/18 = 6% [1, 26] | 1/98 = 1% [0, 6] |
| home + oracle base | 24/58 = 41% [30, 54] | 8/24 = 33% [18, 53] | 8/98 = 8% [4, 15] |
| **home + seen base** | **21/59 = 36% [25, 48]** | **0/21 = 0% [0, 15]** | **0/98 = 0% [0, 4]** |

- Step 2 is a pick-place step (no drive) in cab and sink, so most of the step-2 row is run noise; the only driven step 2 is fix (open cabinet): seen 0/6, oracle 3/5, home 0/6. Step 3 (cabinet in sink, drawer in cab) is driven in every chain: seen 0/21 against oracle 8/24 (cab drawer 0/13 vs 7/13; sink cabinet 0/8 vs 1/8).
- **Goal error and cost (35 drives).** Not found after the full search 5/35 (search 287-430 steps, all counted against the step). 16/35 searched; search steps median 0, max 430; drive steps median 46 (90th percentile 430). Goal error against the oracle goal (30 drives with a goal): cabinets median 18.6 cm, drawers 51.2 cm, 4.8 deg; within 10 cm and 10 deg 4/30. Part of the cabinet error is definitional (the oracle offset is the fixture centre with the constant 0.10 m side offset; the seen one is the handle), and after the drive 12/14 cabinets sit 0.6-0.67 m ahead within 0.2 m of centre, near the demo pose.
- **Why the drawers fail.** After step 2 in cab the target drawer (the nearest top drawer, defined by the simulator) is straight ahead, 0.5 m in front. The sentence ("Open the left/right drawer.", side from the sign of its offset) is ambiguous there, and the pointer picks a drawer that is already to that side. The robot barely moves (median 22 steps, "at goal"), and the step's drawer stays ahead in 11/16 drives (beside in 5). The graded drawer then fails; whether the policy opened the neighbouring drawer instead was not checked. The oracle has the fixture identity for free; perception has only the words.
- **Means for the system:** at a seam the base goal must come from a fixture the agent can name without ambiguity. The geometry works (2 cm points, 10 deg facing, cabinets placed near the demo pose); the fixture identity does not. The next version should pass the fixture the previous step left or the agent's chosen pixel (point, not "left drawer"), and cap the search (5 failed searches cost 287-430 steps each). Seen base is not yet a replacement for the oracle: 0/98 chains against 8/98.
- **Not run:** a point-specified drawer (agent pixel) instead of the sentence; a fixed ladder_starts.json (rendered resets, both drawer sides) for the oracle; more fix scenes (n = 5-6).
- CSVs: `results/2026-11-29_policy_only_ladder_sentence_all18_300k_seen_{cab,fix,sink}_gated_home_base_seen.csv`. Summary: `python scripts/ladder_home_summary.py results/parts/ladder_sentence_all18_300k results/parts/ladder_sentence_all18_300k_jb results/parts/ladder_sentence_all18_300k_seen`.

## Nov 29, 23:30. Framing test 2: driving the base to the demo-start offset does not close the new-kitchen gap; stock resets already start there (followups item 27)
- **Question (Adi, framing test 2):** before a single-step call, drive the base so the task's fixture sits at its demo-start offset. Does that recover the gap between all-new kitchens and target kitchens, with the policy unchanged?
- **Run.** policy/predrive_eval.py, 18-task sentence policy 300k, perfect sentence (RoboCasa's), 3 smoke tasks x seeds 1000-1049 x scene sets target / new_layout / all_new (`RUA_SCENES`), modes: plain (rerun of the baseline on the same scenes), seen (policy/base_seen.py: pointer_v1 + depth finds the drawer handle, the microwave button or the pick-place object, facing from the depth plane, goal at the perceived stock-reset offset in target kitchens; images, depth, camera poses, odometry and the sentence only), oracle (labelled upper bound: the fixture's simulator pose at its stock-reset offset). Drive and homing steps count against the horizon. CPU jobs 35130749 and fill-in 35137942 (11 cells short from asset-load flakes; resume by seed); every cell has 50 rows. Pick-place anchors on the object: the pointer cannot see the cabinet at reset (place visibility <= 0.025 in 20/20 calibration resets).

| scenes | mode | drawer | pick-place | microwave | pooled | recovery vs all_new plain | vs new_layout plain |
|---|---|---|---|---|---|---|---|
| target | plain | 36/50 | 22/50 | 26/50 | 84/150 = 56% [48, 64] | 1.00 | 1.00 |
| target | seen | 35/50 | 21/50 | 17/50 | 73/150 = 49% [41, 57] | 0.76 | 0.52 |
| target | oracle | 33/50 | 23/50 | 23/50 | 79/150 = 53% [45, 60] | 0.89 | 0.78 |
| new_layout | plain | 36/50 | 19/50 | 6/50 | 61/150 = 41% [33, 49] | 0.50 | 0.00 |
| new_layout | seen | 28/50 | 18/50 | 7/50 | 53/150 = 35% [28, 43] | 0.33 | -0.35 |
| new_layout | oracle | 25/50 | 19/50 | 13/50 | 57/150 = 38% [31, 46] | 0.41 | -0.17 |
| all_new | plain | 22/50 | 13/50 | 3/50 | 38/150 = 25% [19, 33] | 0.00 | -1.00 |
| all_new | seen | 21/50 | 13/50 | 1/50 | 35/150 = 23% [17, 31] | -0.07 | -1.13 |
| all_new | oracle | 24/50 | 16/50 | 2/50 | 42/150 = 28% [21, 36] | 0.09 | -0.83 |

Recovery = (score - low plain) / (target plain 84 - low plain), low = all_new plain 38 or new_layout plain 61.
- **Why nothing to recover:** at stock reset the fixture already sits at the demo offset in every kitchen set: median fixture offset (forward/left m, yaw) pick-place 0.61/0.01 to 0.62/0.04, microwave 0.56-0.57/-0.02 to 0.01, all -90 deg, the same in target, new_layout and all_new. The oracle goal is 4-7 cm from the start pose for pick-place and microwave. RoboCasa places the robot relative to the task's fixture in any layout, so base placement is not the cause of the new-kitchen gap. The drawer differs only in side (target median left offset 0.30 m vs 0.45-0.46 m in new kitchens; the oracle offset file always puts the drawer to the left, see 22:50).
- **Driving costs a little.** Oracle on target 79 vs 84 (microwave 23 vs 26, drawer 33 vs 36), seen 73 (microwave 17/50: drive 20 steps median plus homing, ending within 8 cm / 3 deg of the oracle goal in 37/50). In new layouts the oracle helps only the microwave (13 vs 6/50, p about 0.13) and hurts the drawer (25 vs 36). Seen goals: drawer 10-14 cm / 3-5 deg from the oracle goal (median), microwave 6.5-8 cm / 3 deg, pick-place 12-15 cm; search ran in 2-14 of 50 episodes per cell.
- **Means for the system:** for single-step tasks in new kitchens, the agent need not move the base: the stock start is already where the demos start, and moving costs 3-11 points. The new-kitchen gap is in what the policy sees (style, fixture models; journal 18:00), not where it stands. Base placement matters at seams (22:50), where the previous skill leaves the base in the wrong place.
- **Not run:** new_style scenes; other policies; starts perturbed away from the demo offset (where a drive would have something to fix).
- CSVs: `results/2026-11-29_policy_only_predrive_sentence_all18_300k_{target,new_layout,all_new}_{plain,seen,oracle}.csv`. Summary: `python scripts/predrive_summary.py results/parts/predrive_sentence_all18_300k`.

## Nov 29, 23:20. Correction to the seam oracle (21:20 entry)
- `policy/ladder_starts.json` fixture offsets are identical in all 20 "stock resets" per task (OpenCabinet 0.626 / 0.098 / -90 deg, OpenDrawer 0.633 / 0.471 / -90 deg): the probe did not vary the kitchen between resets. So `gated_home_base_oracle` did not place the next fixture "at its demo-median offset"; it placed it at one kitchen's offset, always with the drawer 0.47 m to the robot's left, while 13 of 20 target drawers in the seen-base calibration sit on the right.
- What still holds: the oracle run's successes are simulator-graded (8/98 all 3 steps vs 1/98 with homing only), so moving the base at a seam does help. What does not hold: that it is the demo offset that helps, and the 24/58 = alone equality as evidence of "back in the training zone". The arm-joint result (joint home = Cartesian home) does not depend on these offsets.
- The seen-base mode used its own offsets measured at varied resets (`policy/ladder_seen_offsets.json`), so it is not affected.
- Rerun planned: offsets from the demos' own saved initial states (per side), oracle and seen modes, same scenes.

## Nov 30, 00:40. Composite fine-tune (varied starts from composite segments) does not fix the seam without a reset
- **Question (Adi's order 2, the key test):** does fine-tuning on composite demo segments (compft_sentence_all18_60k_segstats, seed 0, 60k steps from the 300k 18-task sentence policy, per-subtask normalization) make chain step 2 succeed after a passed step 1 WITHOUT homing? Prediction written before (varied-starts helper): at least 8/64.
- **Run:** policy/slurm/multistep_score.sh (job 35125034 waited for the 60k checkpoint), chains cab / fix / sink, gated (no reset) and step 2 alone, seeds 2000-2094 (scenes 50 / 21 / 37; fix lost scenes to load errors as before), CPU.
- **Result, step 2 given step 1 passed, no reset:** cab 0/38, fix 0/8, sink 2/13; pooled **2/59 = 3% [1, 12]** vs 1/64 for the 300k policy. Step 2 alone: 56/108 = 52% [42, 61] vs 49/108 = 45%. Step 1: 59/108 vs 56/108. Prediction failed.
- **Why (first look):** step 2 still starts with the hand about 0.6 m from its demo start (eef offset 0.59 to 0.66 m), as before. Composite segments start from states the demos reached at the end of the previous subtask, in composite scenes, with composite sentences; the chain seams start from where this policy left the arm after a different atomic task. The fine-tune did not learn to act from those.
- **Means:** with this data, homing stays required at seams (always-reset 16/108 full 2-step). Other compft seeds (1, 2) and the MimicGen-added run (vs_mg) are training; their chain scores will say whether this is a seed effect. Composite and 18-task scores of this checkpoint are still running.
- CSVs: results/2026-11-30_policy_only_ladder_compft_sentence_all18_60k_segstats_60000_*.csv

## Nov 30, 01:00. Self-homing seam data: teach the policy to bring itself back (followups item 31; running)
TABLE THIS FILLS: the multi-step table (chains without reset).
- **Question:** the composite fine-tune did not fix the seam (2/59 step 2 after a passed step 1, no reset). Composite segments start where a human left the arm in a composite scene; the chain seam starts where THIS policy left the arm after a different atomic task. If we record the scripted Cartesian home from exactly those states, under the next step's sentence (plus the step-2 rollout when it then succeeds), and fine-tune on it, does the policy home itself and do step 2 without a reset?
- **Data (policy/seam_collect.py):** chains cab, sink, fix on collection seeds 6000+ (never 1000-1099, 2000-2094, 5000-5099), acting policy fs_mse_sentence_all18 300k on CPU. Step 1 gated, its full budget; pass or fail, the arm is driven to the step-2 task's demo frame-0 pose (policy/home_poses.json) by homing.py's proportional controller, gripper open, with the arm action clipped to the step-2 task's action q01..q99 (unclipped homing turns the wrist at up to 2-4x the demos' q99), no settle frames recorded, cap 200 steps (capped homings are not saved). Then step 2 runs with the policy from the homed state; if it passes, its frames follow the homing frames in the same episode. Each saved seed becomes an episode of the virtual task `<step-2 task>__self_seamhome` (PickPlaceCounterToCabinet, PickPlaceSinkToCounter, OpenCabinet; policy/self_collect.py build), normalized with that task's statistics from the init checkpoint.
- **Training (planned):** fine-tune from fs_mse_sentence_all18 300k on the 18 tasks' demos plus the 3 seam tasks, 25% of draws from seam frames (new `--self-frac`), 25k steps, compft's lr (1e-4 head, 5e-5 vision, warmup 1000, cosine), cams left wrist, mse. Run name `vs_selfhome_sentence_all18_25k`, so the watcher's block 2e scores the final checkpoint on the chains (gated no reset + step 2 alone, seeds 2000-2094, as compft) and the 5 composites, and step 2 scores the 18 atomic tasks (100 each).
- **Prediction (written before any data):** step 2 after a passed step 1 without reset rises from 1/64 (300k) and 2/59 (compft) to about 8/60 (plausible range 4 to 14), still below always-reset (16/61), because the policy has to learn both the homing and the hand-over from far, scene-specific states with a few hundred episodes. Step 2 alone stays within 5 points of 49/108. The 18 atomic tasks stay within 3 points of 921/1800. If step 2 without reset stays at or under 3/60, the seam is not a missing-behavior problem the data can teach at this size.

## Nov 30, 02:30. Seam oracle with demo offsets per side, and seen base v2 (followups item 30)
TABLE: multi-step table (chains).
- **Probe bug (why ladder_starts.json had one offset).** `ladder_home.compute_starts` ran its 20 "stock resets" right after `sim.reset_to_episode`, which calls `env.set_ep_meta(demo meta)`. robosuite keeps that metadata until `unset_ep_meta()`, so every reset rebuilt the last demo's kitchen (layout, fixture refs, robot base pose); the seed only changed nothing that mattered. Fixed (`unset_ep_meta` before the stock resets; a local check gives 4/4 distinct resets, the cluster run 20/20). Also: the demo sentence must come from the episode's extras file, not `env._ep_meta` or `get_ep_meta()` (the latter recomputes it from the live env; one local run gave the other side word for demo 0).
- **Demo offsets (new file `policy/ladder_starts_v2.json`, `python -m policy.ladder_home starts2`; jobs 35152571 + merge 35152572; 150 demos per task, fixture root body pose at demo frame 0, robot frame).** Median forward / left (m), relative yaw -90 deg in every demo:

| task | cluster | n | forward (p10-p90) | left (p10-p90) |
|---|---|---|---|---|
| OpenDrawer | "left drawer" | 85 | 0.604 (0.56-0.65) | +0.460 (0.40-0.50) |
| OpenDrawer | "right drawer" | 65 | 0.602 (0.56-0.64) | -0.465 (-0.63 to -0.41) |
| OpenCabinet | y > 0 / y < 0 (no side word) | 82 / 68 | 0.614 / 0.609 | +0.068 / -0.068 |
| PickPlaceCounterToCabinet (cab) | y > 0 / y < 0 | 63 / 87 | 0.615 / 0.613 | +0.068 / -0.069 |
| TurnOnSinkFaucet (sink) | y > 0 / y < 0 | 78 / 72 | 0.503 / 0.494 | +0.073 / -0.062 |
| PickPlaceSinkToCounter (sink) | y > 0 / y < 0 | 74 / 76 | 0.501 / 0.505 | +0.060 / -0.069 |

  Drawer side word matches the sign of y in 150/150 demos. Spread (median absolute deviation) 2-4 cm in each coordinate; the drawer's side offset grows with drawer width (RoboCasa places the robot width/2 + 0.20 m beside it). The fixed stock resets (20 per task) agree with the demos (drawer 0.61/+0.48 and 0.60/-0.46; cabinet 0.60/+0.05 and 0.60/-0.08) and with the earlier `runs/stock_fixture_offset.py` (cabinet 0.60 ahead / 0.06 side, drawer 0.48 side). v1 had one kitchen: cabinet 0.626/+0.098, drawer 0.633/+0.471 (left only).
- **Runs.** 18-task sentence policy 300k, chains cab / fix / sink, seeds 2000-2094, CPU array 35156816 (day + scavenge), all 95 rows per cell, no tracebacks. Modes: `gated_home_base_oracle2` (ORACLE, labelled: as the 21:20 oracle, `--starts-file policy/ladder_starts_v2.json`, the cluster whose side matches the step sentence's side word, nearest cluster when it names none) and `gated_home_base_seen2` (images, depth, odometry and the sentence only: every peak of pointer_v1's map holding >= 25% of its maximum, in cameras with visibility >= 0.02 for drawers (0.5 for cabinets), lifted with depth; drawers also need handle height 0.3-1.0 m and |left| <= 0.3 m; the nearest such point in front is the fixture; the side word picks the perceived-offset cluster of `ladder_seen_offsets.json`; search capped at 100 turning steps, then face back; second look re-finds the first point). Code: commits f9f89e02 to 2dec5ac4.
- **Before the run, a local probe** of the drawer step at cab resets (seeds 2000-2029, 20 valid scenes) showed why v1 picked the wrong drawer: the target drawer straight ahead is often seen only by the camera whose overall pointer visibility is low (0.03-0.07), while the other camera sees a drawer beside the robot with visibility 0.9. With the rules above, the seen point is on the target drawer in 8/20 scenes (v1 1/20) and on a wrong drawer in 0/20 (v1 4/20).

**Pooled over 3 chains, same 98 scenes as the 21:20 and 22:50 entries (Wilson 95%)**

| mode | step 2 given step 1 passed | step 3 given step 2 passed | all 3 steps |
|---|---|---|---|
| Cartesian home (gated_home) | 18/56 = 32% [21, 45] | 1/18 = 6% [1, 26] | 1/98 = 1% [0, 6] |
| home + old oracle (one kitchen's offsets) | 24/58 = 41% [30, 54] | 8/24 = 33% [18, 53] | 8/98 = 8% [4, 15] |
| **home + oracle2 (demo offsets, side word)** | **20/56 = 36% [24, 49]** | **6/20 = 30% [15, 52]** | **6/98 = 6% [3, 13]** |
| home + seen v1 | 21/59 = 36% [25, 48] | 0/21 = 0% [0, 15] | 0/98 = 0% [0, 4] |
| **home + seen2** | **18/56 = 32% [21, 45]** | **0/18 = 0% [0, 18]** | **0/98 = 0% [0, 4]** |

On all 127 valid scenes of the new run (the old cells lost some scenes to load errors): oracle2 step 3 given 2 8/25 = 32% [17, 52], all 3 8/127 = 6% [3, 12]; seen2 2/22 = 9% [3, 28], all 3 2/127 = 2% [0, 6].
- **Oracle, corrected.** With demo offsets on the commanded side, the oracle keeps its gain: step 3 given step 2 30% vs 6% with homing alone, all 3 steps 6/98 vs 1/98 (8/98 with the one-kitchen offsets; the difference is within noise). So the 21:20 conclusion stands with the right reason: putting the next fixture where the demos have it, on the side the sentence names, closes most of the seam. Cab drawer step 3: oracle2 5/10 vs old oracle 7/13. Oracle drives take a median of 29 steps; 5/34 hit the 300-step cap (base blocked; those end 1.0-1.2 m from the drawer and fail).
- **Seen2: right fixture more often, still no chains.** Over 22 drives with a goal, the seen goal is a median 5.3 cm / 5.2 deg from the oracle2 goal (15/22 within 10 cm and 10 deg; v1 drawers 51 cm), and the seen point lies on the target fixture (<= 35 cm from its centre) in 18/22. The cabinet steps are near the oracle goal (fix 2.5 cm, sink 4.0 cm median). But 9/31 searches found nothing, and on the cab drawer (10 drives on common scenes) 4 picked a neighbouring drawer (goal 45-50 cm off; the target ends 0.92-0.99 m to the side), 2 were not found, and 4 of the right-drawer drives hit the nav cap or ended 20 deg off; one succeeded (seed 2064, outside the common scenes). The drive also costs more (median 88 steps with search vs 29) out of the same 750-step budget. Sink step 3 (cabinet): seen2 0/8 vs oracle2 1/8 with goals 4 cm apart, so there the policy fails at the oracle pose too.
- **Means for the system:** at a seam, base placement is the fix (oracle2), and a perceived goal can now be accurate when it finds the right fixture (median 5 cm). What blocks the system version is which fixture: the pointer, asked for "the left/right drawer", sees the drawer ahead only weakly. The agent should name the fixture by a point it already has (the previous step's own pixel or a map of fixtures seen at the chain start), not by the sentence at the seam.
- **Not run:** a fixture map from the chain start; point-format checkpoints; more fix scenes (n = 6). Seen2's drawer rules (low-visibility gate, |left| <= 0.3 m) were tuned on cab resets of seeds 2000-2029, which overlap the test seeds; the probe was at reset, not at the seam.
- CSVs: `results/2026-11-30_policy_only_ladder_sentence_all18_300k_v2_{cab,fix,sink}_{gated_home_base_oracle2,gated_home_base_seen2}.csv` (code_commit in the rows is the cluster copy's stale tag be9e099f-dirty; the code is Mac commit 2dec5ac4). Summary: `python scripts/ladder_home_summary.py results/parts/ladder_sentence_all18_300k results/parts/ladder_sentence_all18_300k_jb results/parts/ladder_sentence_all18_300k_seen results/parts/ladder_sentence_all18_300k_v2`.

## Nov 30, 03:05. 3D point-map seeds in all-new kitchens (new-kitchen table)
- **Run:** fsc_points_3d_dist seeds 1 and 2 (20k, same recipe as seed 0), RUA_SCENES=all_new, 3 smoke tasks x 50, seeds 1000-1049 (jobs 35159336-7, CPU).
- **All-new kitchens:** seed 0 53/150 = 35% [28, 43]; seed 1 55/150 = 37% [29, 45]; seed 2 31/150 = 21% [15, 28] (pick-place 1/50, microwave 2/50). Pooled 139/450 = 31% [27, 35] vs the 18-task sentence policy 38/150 = 25% and the 3-task sentence smoke checkpoint 18/150 = 12%.
- **Target (watcher, 100 per task):** seed 1 151/300 = 50% [45, 56]; seed 2 still scoring.
- **Means:** the point-map advantage in new kitchens holds on 2 of 3 seeds; seed 2 is weak on pick-place and microwave, so the seed spread is large. Share-of-target for seeds 1-2 once seed 2's target score lands.
- CSVs: results/2026-11-30_policy_only_unseen_all_new_fsc_points_3d_dist_seed{1,2}_20000_*.csv

## Nov 30, 03:55. Plan: an 18-task point-map policy for new kitchens (new-kitchen table; followups item 34)
TABLE: new-kitchen generalization (multi-step in new kitchens needs an 18-task policy with the input that survives new kitchens).
- **Why.** On the 3 smoke tasks the point map with distance channels (points_3d_dist) keeps 31-37% in all-new kitchens on 2 of 3 seeds, against 25% (38/150) for the 18-task sentence policy (journal Nov 30 03:05). Chains need 18 tasks, so the point-map input has to be trained on all 18.
- **Data check (Bouchet, Nov 30 03:50).** Center labels (`$SCR/labels_center`, the test-time perfect-command points) exist for all 18 tasks, one line per demo (500 to 543), from the Nov 29 relabel arrays. Depth for left + wrist (`$SCR/depth3`) exists only for the 3 smoke tasks (514, 502, 543 demos, 3 cameras, 2.2-3.5 GB each). `$SCR/depth` has all 18 tasks but left + right only, and `$SCR/poses3` has camera poses only. So depth3 is missing for 15 tasks.
- **Fix.** Re-render the 15 tasks into depth3 with left + wrist (policy/rerender.py, array 35167273, day CPU, 180 chunks of 50 demos, resumable). Scratch use is 1.16 of 10 TB; this adds about 30-40 GB and 7,500 files. A follow-on job (35167274, policy/slurm/pm_all18_enqueue.sbatch) checks the counts, runs the depth spot check on the new tasks (hindsight grasp within 5 cm on 90% of 20 demos per task, left + wrist), loads one points_3d_dist sample per task, and only then appends the training line to runs/queue.txt. Training cannot start on missing depth.
- **NavigateKitchen: included.** Its center label has no grasp point and a place point at the base goal on the floor (env.target_pos), which is also what eval.py's perfect command gives, so training and test agree. Two limits: the distance channel is zero beyond 1.5 m, so the goal shows only near the end; and its kv_text is "skill navigate to dishwasher" for all 500 demos (the template's fixed name, not the goal fixture), so the text carries no goal. Expect Navigate to stay near the sentence policy's level. Dropping it would make the 18-task comparison unequal, so it stays.
- **Recipe: from scratch, 300k, batch 64, left + wrist, mse, all demos, seed 0, save every 10k (resumes across the 2-day limit).** One change against fs_mse_sentence_all18 (the format and its labels and depth). Not initialized from the sentence 300k checkpoint: the input layers have the same shapes (points_3d_dist is plain DEM), but the images are distance maps, not color, so the vision weights would start trained on the wrong input, the text changes to kv_text, and both comparison rows (3-task points_3d_dist, 18-task sentence) were trained from scratch. A fine-tune would also mix two changes. (train.py's init_from would also build a PointDEM for points_3d_dist; not fixed, not used.)
- **Ladders.** policy/ladder.py sent only the sentence to every step, so point formats had no command there. Now each step of a point-format checkpoint gets the perfect command for that step's own fixture (the chain's chosen cabinet or drawer, through a view of the env whose fixture attribute is that fixture), and the env renders depth for point-map formats. Local check on cab seed 2003: the cabinet and drawer commands point at handles named for the chosen fixtures. Tests: tests/test_ladder.py (2 new), full suite 256 passed.
- **Then (followups 34):** watcher target scores every 50k; all-new scores at 100k, 200k, 300k (3 smoke tasks x 50, seeds 1000-1049, against 38/150); gated and gated-with-homing ladders in all-new kitchens for the point map and the sentence 300k policy, same seeds.
- **Not run yet:** any of the training or scoring; the depth re-render was pending (priority) at 03:55.

## Nov 30, 04:35. Seam with a fixture map from the chain start: the right fixture, accurate goals, still no chains (followups item 32)
TABLE THIS FILLS: the multi-step table (chains).
- **Question:** seen2 (02:30) placed the base accurately when it found the right fixture, but at the seam the pointer, asked for "the left/right drawer", often picked the wrong one. If the robot maps the named fixtures once at the chain start, where the sentences were written (the drawer's side word is its side at the start; the chain's fixture is the nearest of its type to the start pose), and drives back to the stored point with odometry at each seam, does the seam close like the oracle's?
- **Method.** Ladder mode `gated_home_base_map` (policy/base_seen.py `map_fixtures`, `place_base_map`; policy/ladder.py `build_map`, `home_base_map`; tests in tests/test_base_seen.py). Before step 1, from the stock start pose: pointer_v1 + depth lift every strong peak for each later cabinet / drawer step's sentence (drawers: handle height 0.65-0.9 m, visibility gate 0.02); the map keeps the candidate nearest the start pose on the side the sentence names (0.1 m slack). Only while a fixture has no candidate: turn in place toward the named side (45, 90, 135 deg, at most 60 steps per turn, 200 in total), then drive back to the start pose; those steps count against step 1's budget. The fixture's facing is the depth-plane normal rounded to the start heading's 90-deg grid (kitchen fixtures are axis-aligned and a stock start faces a fixture squarely). Each fixture is stored as a world point and facing from the base odometry (the simulator base pose, as in every seen mode: no drift). At each seam: Cartesian home, drive (nav_controller, odometry only, no new look) so the stored handle sits at its demo offset as the cameras see it (policy/ladder_seen_offsets.json, side cluster from the sentence; the v2 demo offsets in policy/ladder_starts_v2.json are for the fixture body centre, which the cameras do not see; stock starts match the demos within 2-4 cm, journal 02:30), home again; the sentence is unchanged. Oracle2 goal (labelled, simulator) logged for grading only.
- **Tuning set: seeds 7000-7059 only** (`--map-probe`: map built and graded, no policy; cab on the Mac, seeds 7000-7039, 26 valid scenes; fix and sink on the cluster, job 35160738). Four rounds, each change from a failure seen on those seeds: (1) plane facings leaned 6-20 deg toward the viewing camera (goal 14 cm / 16 deg median) -> 90-deg snap (3 cm / 0 deg); (2) drawers straight ahead (|left| 0.03-0.06 m) were dropped by the side word -> 0.1 m slack; a point on the counter top (z 0.97 m) and lower drawers (z 0.37-0.51 m) -> height 0.65-0.9 m; (3) always taking one look-around turn fixed 1 of 26 scenes and cost about 200 steps (turns stall against the counter) -> dropped; 60 steps per turn, return to the start pose. Final tuning numbers: cab drawer right fixture 18/26, fix cabinet 15/18, fix drawer 18/18, sink cabinet 29/31; goal 3-5 cm / 0 deg median. The test seeds 2000-2094 were not looked at before the rules were frozen.
- **Run.** 18-task sentence policy 300k, chains cab / fix / sink, seeds 2000-2094 (same scenes as 21:20, 22:50, 02:30), CPU array 35161627 (day,scavenge; 16 CPUs, 8 shards per chain; 1 h 37 min), 95 rows per chain, no tracebacks. Code: commits 5783409a to 6c349200 (rows carry the cluster copy's stale tag be9e099f-dirty).

**Pooled over 3 chains, same 98 scenes as the 21:20, 22:50 and 02:30 entries (Wilson 95%)**

| mode | step 2 given step 1 passed | step 3 given step 2 passed | all 3 steps |
|---|---|---|---|
| Cartesian home (gated_home) | 18/56 = 32% [21, 45] | 1/18 = 6% [1, 26] | 1/98 = 1% [0, 6] |
| home + oracle2 (demo offsets, side word; ORACLE) | 20/56 = 36% [24, 49] | 6/20 = 30% [15, 52] | 6/98 = 6% [3, 13] |
| home + seen2 (look at the seam) | 18/56 = 32% [21, 45] | 0/18 = 0% [0, 18] | 0/98 = 0% [0, 4] |
| **home + map (look at the chain start)** | **17/51 = 33% [22, 47]** | **0/17 = 0% [0, 18]** | **0/98 = 0% [0, 4]** |

On all 127 scenes valid in both new runs: map step 3 given step 2 3/21 = 14% [5, 35], all 3 steps 3/127 = 2% [1, 7]; oracle2 8/25 = 32% [17, 52], 8/127 = 6% [3, 12]; seen2 2/22 = 9% [3, 28], 2/127 = 2% [0, 6]. Step 1: map 70/127 vs 78/127 for every other mode.
- **Map accuracy at the chain start (127 scenes, 150 mapped fixtures; graded against the simulator).** Found 148/150; right fixture (nearest fixture of the kind to the mapped point) 120/150 = 80% (cab drawer 41/62, fix cabinet 19/23, fix drawer 22/23, sink cabinet 38/42; seen2 at the seam: 18/22 among drives that found something, 9/31 found nothing). Goal against the oracle2 goal: median 4.0 cm (cab drawer), 2.0 / 3.7 cm (fix cabinet / drawer), 5.0 cm (sink cabinet), 0 deg in every chain; right fixture only 1.9-4.5 cm; within 10 cm and 10 deg 98/148. The cab drawer is the weak case: 19 of 62 maps chose a neighbouring drawer or another counter's drawer (goal 45-100 cm off).
- **Cost.** Look-around at the start in 37/127 scenes (cab 29/62, fix 8/23, sink 0/42), median 84 steps, max 268. Drives at the seam: cab before step 3 median 34 steps (4/10 hit the 300-step cap, base blocked, as oracle2's 4/10), fix before step 2 25 steps, sink before step 3 2 steps.
- **Why no chains.** (a) The look-around hurts step 1: on the cab and fix scenes where the robot turned and came back, step 1 lost 12 and gained 4 against oracle2's identical step 1 (sign test p = 0.08); on scenes without a turn step 1 matched in every scene (0 lost, 0 gained: the policy is deterministic). Returning to the start pose within 5 cm / 1.7 deg is not the same start for this policy, and the turn spends up to 268 of the step's steps. (b) Sink step 3 (cabinet): the map drives to within 2 cm of the oracle2 goal in 8/8 seams and the step fails 8/8; oracle2 1/8 from the same pose. The policy fails there at the oracle pose too, as with seen2. (c) Cab drawer step 3: 7 seams on the common scenes. 3 mapped a neighbouring drawer (goal 50-69 cm off) and 1 a wrong spot on the right drawer (104 cm); 4 drives hit the 300-step nav cap (base blocked; oracle2 4/10); only 2021 (3.7 cm, at goal) and 2022 (1.7 cm goal, capped but ended 0.52/0.34 m) reached about the demo pose, and both failed (oracle2 5/10 over its 10 seams). Over all 127 scenes the map's 3 full chains are cab 2023, cab 2064 and sink 2093.
- **Means for the system:** a map from the chain start solves the fixture identity mostly (80% right, 2-5 cm, 0 deg on all four fixture kinds, vs seen2's frequent misses at the seam), but the chain still does not complete, for reasons now outside perception: looking around before step 1 perturbs step 1, the base gets blocked on the way to the drawer, and step 3 of the sink chain fails even at the oracle pose. The oracle's 6/98 against 0/98 rests mostly on 5 cab drawers, with n = 10. Next: map without moving the base before step 1 (look only, or look-around after step 1 when the arm is homed anyway), and give the base a path planner around counters before driving to a drawer.
- **Not run:** a map built after step 1 (at the first seam); a drift model for odometry; point-format checkpoints; more fix scenes (n = 2 at step 3).
- CSVs: `results/2026-11-30_policy_only_ladder_sentence_all18_300k_map_{cab,fix,sink}_gated_home_base_map.csv` (all 95 rows per chain). Summary: `python scripts/ladder_home_summary.py results/parts/ladder_sentence_all18_300k results/parts/ladder_sentence_all18_300k_jb results/parts/ladder_sentence_all18_300k_seen results/parts/ladder_sentence_all18_300k_v2 results/parts/ladder_sentence_all18_300k_map`. Tuning probe rows: results/parts/ladder_map_probe_tune4 on Bouchet (fix, sink); cab probe on the Mac (not kept).

## Mon Nov 30 16:00 - 3D point-map seeds on target kitchens (research C18-4, partial)
- **Run (already finished on the cluster, CSVs synced before SSH expired):** fsc_points_3d_dist seed 1 and seed 2 at 20k, target split, 100 episodes per task, seeds 1000-1099, perfect commands, clean depth.
- **Result.** Seed 1: OpenDrawer 86/100, PickPlace 36/100, Microwave 29/100, pooled 151/300 = 50% [45, 56], against seed 0 154/300 = 51% [46, 57] (85/35/34). Seed 2: only Microwave is synced: 9/100 [5, 16], against 34 and 29 for seeds 0 and 1. Seed 2's drawer and pick-place target CSVs are still on the cluster.
- **Reading.** Seed 2's all-new microwave (2/50) and pick-place (1/50) weakness is at least partly a weaker checkpoint, not a transfer effect: its target microwave is already a third of the other seeds'. Share kept on all-new: seed 0 0.64, seed 1 55/150 / 0.50 = 0.73. Seed 2's share waits on its other two target tasks. Report as "2 of 3 seeds" until then.
- **Not run:** anything new (Bouchet SSH expired at about 05:00, Duo needed).

## Mon Nov 30 16:45 - Self-homing fine-tune: the policy homes itself at the seam (followups 31; TABLE: multi-step, chains without reset)
- **Run.** vs_selfhome_sentence_all18_25k (seed 0): 25k fine-tune from fs_mse_sentence_all18 300k, 25% of draws from 346 scripted homing episodes (73k frames, collected on seeds 6000-6479, step-2 sentence, then step 2 when it passed). Scored by multistep_when_ready (35167746): chains cab / fix / sink, mode `gated` (NO homing between steps) and `alone2`, seeds 2000-2094, CPU. Prediction (journal 01:00): step 2 after a pass 8/60 (research C16-4: 3-9/60).
- **Result.** Step 2 after a step-1 pass, no reset: 21/76 = 28% [19, 39] over all valid scenes. On the 108 scenes shared with the base policy's gated run: 18/71 = 25% [17, 37] against 1/63 = 2% [0, 8] (cab 12/42 vs 1/42, fix 2/10 vs 0/7, sink 4/19 vs 0/14). Step 2 alone (alone2) 61/116 = 53% [44, 61], no loss. Step 1 76/115 = 66% [57, 74] (base about 58% on the same scenes). All 3 steps 2/115.
- **Check (surprise over 15 points).** home_steps is empty in every row (no external homing ran); the training scenes (seeds 6000+) do not overlap the test seeds; passing step-2 episodes take 236-700 steps, longer than a fresh step 2, consistent with the policy homing first. The result sits at the level of external Cartesian homing (18/56 = 32%, journal 02:30), the ceiling the data was built to copy, so it is not too good to be true.
- **Reading.** Prediction missed low (8/60 said, 18/71 got). A small amount of scripted recovery data teaches the policy to return to a demo-like start by itself, recovering most of what an external homing call buys. One seed only: seeds 1 and 2 queued (A, Nov 30 16:40), scoring waiters 35231211-2.
- **Next.** Seeds 1-2; then self-homing policy + base placement (oracle2) at seams, the chain-level combination.

## Mon Nov 30 17:16 - Self-homing policy on hand-offs: helps only the states it was trained on
- **Data (already run by the 35167746 scoring job):** vs_selfhome_sentence_all18_25k at 25k, hand-off test (policy/handoff.py), 18 tasks x 25 demo scenes (runs/all18_last25.json), conditions `start` (demo's initial scene and sentence) and `agent` (arm left where an agent would leave it, offsets 6-17.5 cm, runs/handoff_agent_offsets.json).
- **Agent hand-offs, no homing:** self-homing 154/450 = 34% [30, 39] vs base 300k 156/450 (paired 34 gained / 36 lost). External homing on the base: 223/450 = 50% [45, 54]. The learned homing does not transfer from post-step-1 seam states to arbitrary agent hand-off poses. Composite FT 141-144/450, MimicGen mix 120/450.
- **Clean starts (same protocol, paired 450):** self-homing 270/450 = 60% [55, 64]; composite FT seed 1 242 (self 74 gained / 46 lost, sign test p 0.013), seed 2 250 (67/47, p 0.08); MimicGen mix 202 (105/37, p < 0.001). Base 300k was never scored on this protocol: submitted 35242120 (handoff start, 18 tasks x 25). An earlier pairing against the base's policy_only rows was WRONG (different scenes and sentences: policy_only draws random kitchens; start replays demo scenes), not used.
- **Reading.** Self-homing is a seam fix, not a general hand-off fix: the agent still needs to home before handing over from an arbitrary pose (or the seam data should include agent-like poses). The MimicGen mix costs clean-start skill (-15 points vs self-homing, -9 vs composite FT): relevant for the narrow4 MimicGen run (followups 35).

## Mon Nov 30 21:55 - D8: chain steps alone, stock pose vs oracle base pose (reachability)
- **Run.** 18-task sentence policy 300k, chains cab / fix / sink, steps 2 and 3 alone (earlier steps' effects set by the simulator), modes alone{2,3} (stock start pose) and alone{2,3}_oracle2 (ORACLE: base first driven to the step's demo-offset pose from the fixture's simulator pose, side-matched; the drive counts against the step's budget). Seeds 2000-2394, array 35247068 (+35272637 refill for 2 cells), deduped by seed, valid scenes only. Some cells are still partial (cab step 2 stock 250, oracle 180; refill running).
- **Result (successes / valid scenes, 95% Wilson; paired = same scenes):**
  - cab drawer (step 3): stock 0/200 [0, 2]; oracle base 136/250 = 54% [48, 60]; drive reached its goal 183/250, step success 136/183 = 74% when it did, 0/67 when the 300-step cap hit. Paired 114 gained / 0 lost.
  - fix cabinet (step 2): 43/94 vs 79/94 = 84% [75, 90] (42/6). fix drawer (step 3): 4/94 vs 55/94 = 59% [48, 68]; at goal 55/71 = 77% (51/0).
  - sink cabinet (step 3): 64/180 vs 103/180 = 57% [50, 64] (48/9). Pick-place steps (cab 2, sink 2): no base move, no change (118/250 vs 85/180; 77/180 vs 68/180).
- **Reading.** Research prediction (cab alone3* 25-40% all scenes, 60-80% at goal) missed low on all scenes (54%) and hit at goal (74%). A fixture step from the stock start pose is almost never doable; from a demo-like base pose it works 54-84%. Together with the product-model check, the 3-step chain ceiling is set by base placement plus the drive reaching its goal (cab drive capped in 67/250). Perception-free D9 (A* path) attacks the second part; real base placement needs a seen goal.
- **Not yet:** chain model with alone_k* (needs the c19 home/oracle2 power runs, refilling).

## Mon Nov 30 21:59: D3 pick-place top-up (research directive D3)
- **Per-save narrow4 rates (50 eps per task, target).** MG: 50k cabinet 41, drawer 36, faucet 30, pick-place 16; 60k 43/37/-/17; 70k 40/37/-/21; 80k 44/-/-/22. Human-only: 50k 41/25/26/13. D11 condition (human-only wins by 5+ points on the 3 non-pick-place skills at 50k) fails: MG 107/150, human 92/150. D11 skipped.
- **Decision.** Pick-place is at 44% (80k), far under D3's 70% bar. Top-up: fine-tune narrow4_mg 150k for 30k on the same 4 tasks with pick-place MimicGen 500 -> 2000 demos (narrow4_mg_ppmg2k_ft30k). Control (same, MG 500): narrow4_mg_ft30k, requested from the queue owner.
- **Prediction.** Pick-place at 30k of top-up: 55-65% (control 45-52%); the other three skills within 4 points of the control.

## Mon Nov 30 23:34 - CORRECTION: eval --save-traj object track was the final position in every frame
- **Bug.** policy/eval.py appended `np.asarray(env.sim.data.body_xpos[...])`, a view into MuJoCo's buffer, so every saved frame of the target object's position (traj "obj") is the object's final position. Found by D12: the object "moved 0.0 cm" even in successful pick-places. Fixed (copy), verified locally.
- **What it invalidates.** policy/failures.py classes that need the object's path: "dropped" and "wrong_place" were never detectable, and "missed_grasp" vs "never_reached" used the final position as the target. Affected: the E5 sorts, the unseen-kitchen pick-place failure line (journal Nov 29 18:00, "never reached in 32 of 35 ... no drops or wrong places"), and the first D12 read tonight (base 22 never reached / 7 missed grasp; narrow4 20 / 8). Where the object never moved, final = start, so "never reached" is right for those episodes; the counts of drops are unknown. The D12 runs are being redone with the fix.

## Mon Nov 30 23:47 - Format study on 18 tasks: 3D point map beats the sentence, same code, paired (research D14 check)
- **Runs.** Sentence: fs_mse_sentence_all18 300k rescored with current code (D14, 35278034; the Nov 28 CSVs came from older code and some scenes differed). 3D: fsc_points_3d_dist_all18 200k (watcher scoring + EGL rerun 35280664). Same recipe except the command format (args.txt identical apart from --format, --labels-dir, --depth-dir). 18 tasks x 50, seeds 1000-1049, target split, perfect commands (3D points from the simulator labels), clean depth.
- **Result (paired on the same 900 task-seed pairs, 95% Wilson):** 3D 611/900 = 68% [65, 71] vs sentence 451/900 = 50% [47, 53]; 234 gained / 74 lost (sign test p << 1e-6). Without NavigateKitchen (the 3D command carries the goal, the sentence cannot): 575/850 = 68% [64, 71] vs 450/850 = 53% [50, 56]. Flat from 150k (581/850 on 17 tasks) to 250k (607/900, research read). The 3D policy reached this at 200k against the sentence's 300k.
- **Caveats.** (1) Perfect points: D16 says the pointing model matches perfect points on drawer and microwave but loses 12 of 30 on pick-place, so the deployable gap is smaller on pick-place. (2) Label bug that cuts against 3D: the SlideDishwasherRack 3D command always says "direction out"; on the 29 "slide in" episodes 3D still scores 21 (sentence 15), so the policy acts on the rack's state, not the word. (3) One seed of the 18-task 3D policy; seed 1 training (at 50k scored, rerun), seed 2 queued (D19). No claim before three seeds.
- **Reading.** The command format matters at 18 tasks, not only on the 3 smoke tasks: a point map plus a 3D target beats the sentence by about 15-18 points with the same data and recipe. D15 (sentence + point-map image, training) separates the depth image from the 3D target.

## Mon Nov 30 23:49 - D16/D18: where the pointer loses pick-place
- **D16 (35278148, 3d_all18 150k, pointer_v1 points, 50 eps each, seeds 1000-1049):** drawer 40/50 (grasp error median 2.2 cm), microwave 33/50 (0.5 cm), pick-place 18/50 vs 30/50 with perfect points. In pick-place the grasp point is good (median 3.7 cm; 35/50 within 5 cm, success 16/35 there; 2/9 at 5-15 cm; 0/6 beyond) but the place point is not: median error 86 cm, pointer confidence 0 in 48/50 (it never finds the cabinet interior at reset; the seam work saw the same, "place role invisible at 20/20 resets").
- **D18 submitted:** pointer grasp + perfect place (35284534; if it is near 30/50 the place point explains the whole loss), and --repoint 4 (35284595: while the gripper is closed, re-point the place target every 4 policy calls on current images, update when confidence > 0). Prediction (research): 24-28/50.

## Tue Dec 01 00:02 - D12 (rerun with the object-track fix): pick-place fails before the lift
- **Runs.** PickPlaceCounterToCabinet, 50 eps, seeds 1000-1049, --save-traj (fixed: per-frame object position), policy/failures.py (wrong_object class added). Base sentence 300k (d12b, 35282872) and narrow4_mg 150k (35282873).
- **Result.** Base 21/50 success; failures 15 never reached (gripper never within 6 cm of the object centre), 10 missed grasp (close, object never rose 3 cm), 4 dropped, 0 wrong object, 0 wrong place. Narrow4 24/50; 16 never reached, 8 missed grasp, 1 dropped, 1 timed out, 0 wrong object, 0 wrong place. Grasp-stage failures (never reached + missed) 25/29 = 86% and 24/26 = 92%.
- **Reading.** Research prediction: grasp-stage 55-75% of failures (missed high: it is 86-92%), wrong object under 10% (hit: 0). Pick-place loses at the approach and the grasp, not at transport or placing; the sentence names the right object (no wrong-object grasps). Caveat: "never reached" uses 6 cm to the object centre; the first (void) read showed many failures at 6-10 cm, so part of "never reached" is a near miss of a large object.

## Tue Dec 01 00:12 - 3D point map + masked training on all-new kitchens (Adi's item 2; research C21-7), and D18 final
- **Run.** fsc_points_3d_dist_mask: the 3-task 3D point-map recipe (seed 0, 20k) with masked training (demos 0-249 grayed outside robot + target, mask re-applied to the point-map image, commit 61c824db). Scored on target and all_new kitchens, 3 smoke tasks x 50, seeds 1000-1049, perfect points; test-time masks: none (plain) or oracle (simulator segmentation; the eval fix of Nov 30 23:58 applies them to point-map images, the first oracle run silently skipped them).
- **Result.** All-new: oracle masks 63/150 = 42% [34, 50] (drawer 36, pick-place 20, microwave 7) vs plain 51/150 (28/18/5); paired 19 gained / 7 lost, sign test p = 0.03. Target: oracle 80/150 vs plain 82/150 (17/19, n.s.). Share of target kept in all-new kitchens: 0.77 with oracle masks, 0.62 plain. References (separate runs, same seeds): unmasked 3D seed 0 all-new 53/150; masked sentence fine-tune with oracle masks 54/150 (sentence baseline 38/150).
- **Reading.** Prediction 40-45% hit. Point map and masks add up in new kitchens: 3D + masks keeps 0.77 of its target score vs 0.64 for 3D alone; masks cost nothing in the training kitchens. Microwave stays weak in new kitchens (7/50) under every input. One seed; oracle masks are an upper bound (SAM 3 masks next).
- **D18 final (pick-place, 3d_all18 150k, 50 eps).** Pointer points 18/50; pointer grasp + perfect place 27/50; re-point the place target every 4 calls while holding 20/50; perfect points 30/50. The place point explains about 9 of the pointer's 12-episode loss; frequent re-pointing does not recover it (research pred 24-28 missed). Arm 2 (re-point once, first time the cabinet is visible above 0.5) submitted 35287607.

## Tue Dec 01 00:21 - D20: pick-place failure classes for the 18-task 3D policy
- **Run.** fsc_points_3d_dist_all18 200k, perfect points, PickPlaceCounterToCabinet, 50 eps, seeds 1000-1049 (same as D12), --save-traj with the fixed object track (35286400).
- **Result.** 32/50 success (base sentence 21/50 on the same seeds). Failures: never reached 11 (6 of them at 6-11 cm, near misses of the object centre; 5 at 31-109 cm), missed grasp 6, dropped 0, wrong place 1, wrong object 0. Base: 15 / 10 / 4 / 0 / 0.
- **Reading.** Research prediction (never reached 3-7, missed 7-11, dropped 2-5) missed on all three: the 3D target cuts every pre-lift class by about a third (25 -> 17) and removes drops (4 -> 0); it does not solve reaching (11 still never within 6 cm). So the 3D gain on pick-place is partly localization and partly a firmer grasp.

## Tue Dec 01 00:40 - Masked fine-tune: three seeds; SAM 3 on the 3D mask policy; D18 arm 2
- **Masked sentence fine-tune (mask_ft_sentence_all18_30k, seeds 0-2), all-new kitchens, oracle masks, 3 smoke tasks x 50, seeds 1000-1049:** 54/150, 54/148, 52/149 (36%, 36%, 35%) against 38/150 for the base sentence policy (25%). New-style: oracle 59/144 and 56/149 for seeds 1-2 (seed 0: 56/150). Plain (no test mask) cells for seeds 1-2 still filling (all-new so far 30/124 and 36/118). The seed-0 gain replicates on 3/3 seeds.
- **SAM 3 masks, 3D + mask policy, all-new (35287625, partial):** pick-place 0/16, drawer 4/7. SAM 3 finds the target object in 8-54% of its calls in the first episodes (mask_found_obj 0.08-0.54; fixture always found), so the mask often removes the object to grasp. With oracle masks the same policy scores 20/50 on pick-place. Mask quality, not the masked input, is the limit for a real system.
- **D18 arm 2 (re-point once, first call with cabinet visibility > 0.5):** 17/50, no gain over the reset point (18/50); perfect place point 27/50. Pointer place-role is the problem, not when it is asked.

## Tue Dec 01 00:47 - D22 four-task table; D18 arm 2 was a null; D21 submitted
- **D22 (target, perfect commands for 3D; Wilson 95%).** narrow4_mg_sentence_150k (4 tasks, human + MimicGen, sentence, final save, 100 eps, seeds 1000-1099) vs fsc_points_3d_dist_all18 200k (18 tasks, 50 eps, seeds 1000-1049): OpenCabinet 89/100 [81, 94] vs 48/50 [87, 99]; OpenDrawer 85/100 [77, 91] vs 42/50 [71, 92]; PickPlaceCounterToCabinet 40/100 [31, 50] vs 32/50 [50, 76]; TurnOnSinkFaucet 78/100 [69, 85] vs 36/50 [58, 83]. The narrow sentence policy reaches 80% on cabinet and drawer, not on pick-place or (just) faucet; the 18-task 3D policy matches it on the fixture tasks and leads on pick-place by about 24 points. Different seeds and episode counts (not paired).
- **D18 arm 2 correction.** --repoint-once-vis 0.5 never fired (0 updates in 50 episodes: the pointer's visibility for the place target never exceeded 0.5), so its 17/50 is the plain pointer run again, not a test of re-pointing. Re-pointing every 4 calls did update in 31/50 episodes, final place error median 64 cm (0/50 within 10 cm; reset value 86 cm). pointer_v1 cannot localize the cabinet interior at any point of the episode.
- **D21 submitted** (35291600-03): perfect grasp, place point shifted 0 / 5 / 10 / 20 cm (seeded horizontal direction, same per seed across sizes), 3d_all18 150k, 50 eps each.

## Tue Dec 01 00:57 - D23 tuning: place point from the cabinet face vs a fixed prior
- **Tuning (seeds 2000-2019, no policy, local probe).** The perfect place point is the cabinet centre at z = 1.85 m in every scene (the old 'labels' set on the Mac put it at 1.475 m; the policy trains on labels_center). base_seen's facing psi points out of the fixture, and the pointer's seen point ('Open the cabinet door.', z 1.1-1.9 m) is a door handle or edge 0.2-0.6 m off the cabinet centre. Variants (median xy error where found, found 14/20): inward along -psi 48-51 cm; along the robot heading from the seen point 46-49 cm; straight ahead of the robot to the seen depth + 0.25 m 17 cm (5/14 within 15 cm). Frozen: the last (commit on command-format-study).
- **Prior check (no perception).** At reset the cabinet centre sits 0.55-0.65 m ahead and within 0.15 m sideways of the robot in every scene (stock start faces it). A fixed offset tuned on 2000-2019 (0.62 m ahead, 0.01 m right, 1.85 m) gives median 7.6 cm, 20/20 within 15 cm on held-out seeds 2020-2039. The fixed prior beats the face rule because the task's start pose already encodes the target; it is a demo prior, valid only when the robot starts at the task's stock pose.
- **Test submitted** (3d_all18 150k, pointer grasp point, 50 eps, seeds 1000-1049): face rule 35292391, fixed prior 35292392. References: pointer place 18/50, perfect place 27/50 (pointer grasp), perfect both 30/50.
- **Label (research agent, 00:57):** the fixed-prior arm reads the layout from RoboCasa's stock-reset convention, not from images: a SHORTCUT baseline (like an oracle), never perception; it will not transfer to chain seams, other kitchens' offsets or the real arm. The face arm is the perception result. command_mode now marks it (_place_prior_SHORTCUT); prior also run on all_new seeds 1000-1049 (35292410) to show where it breaks.

## Tue Dec 01 01:16 - D21 + D23 results: the policy tolerates 20 cm of place error; a face-based place point recovers most of the pointer loss
- **D21 (3d_all18 150k, perfect grasp, place point shifted in a seeded horizontal direction, PickPlaceCounterToCabinet, 50 eps, seeds 1000-1049):** 0 cm 30/50, 5 cm 28/50, 10 cm 28/50, 20 cm 28/50. Flat to 20 cm. Research prediction (flat to 5, ~20 at 10, < 12 at 20) missed: the policy places from what it sees once the target is roughly right; only gross errors (the pointer's 86 cm) hurt.
- **D23 (pointer grasp point, 50 eps, same seeds):** face rule (perception: pointer on the cabinet door, straight ahead of the robot to the seen depth + 25 cm, z 1.85 m; tuned on 2000-2019, frozen) 26/50; cabinet found in 32/50 (median xy error 12.8 cm, success 20/32); not found, fallback to the pointer's place point, 6/18. Paired vs the pointer-only place point (18/50): 11 gained / 3 lost, sign test p = 0.057. Fixed-offset prior (SHORTCUT baseline, not perception) 26/50 on target; on all-new kitchens 21/45 so far. References: pointer grasp + perfect place 27/50, perfect both 30/50.
- **Reading.** Research predictions for D23 hit (error 8-15 cm: 12.8; 23-28/50: 26). A fully perceived command (pointer grasp + face-based place) reaches 26/50 against 30/50 perfect; the remaining loss is mostly the 18 scenes where the cabinet is not found. The place point needs to be within about 20 cm, not exact.

## Tue Dec 1 01:26: D3 pick-place top-up, 10k and 20k (research directive D3)
- **Reference.** narrow4_mg_sentence_150k final (100 eps, target): cabinet 89, drawer 85, pick-place 40, faucet 78. Pick-place flat at 44-48% over 120k-140k (50 eps): a plateau, not a slow climb.
- **Fine-tunes** from that checkpoint, 30k, lr restarts at 1e-4. 50 eps per skill (cab / drawer / pick-place / faucet):
  - control narrow4_mg_ft30k (MG 500): 10k 36/37/21/36; 20k 47/39/18/38.
  - top-up narrow4_mg_ppmg2k_ft30k (pick-place MG 2000): 10k 43/40/12/39; 20k 49/45/21/33.
- **Reading.** The 10k pick-place gap (12 vs 21) closed by 20k (21 vs 18, inside noise). Four times the MimicGen pick-place demos has not lifted pick-place above 42% at 20k; prediction (55-65% at 30k) looks unlikely. Data quality checked: extra demos match the first 500 in length and instruction spread. 30k (100 eps) decides.

## Tue Dec 01 01:26 - Chain table on ~395 scenes: the 3D policy nearly triples cab chains; restore and A* do nothing (D17, C19, C21-5, D9)
- **Runs (seeds 2000-2394, valid scenes only, deduped by seed; all with Cartesian homing at seams).** Base pose by ORACLE2 (side-matched demo offset from the fixture's simulator pose) unless noted.
  - D17: fsc_points_3d_dist_all18 240k, per-step perfect 3D points, oracle2 base (35278164).
  - Sentence 300k: home only; home + oracle2; home + scene restore (C19-4 CONTROL); home + oracle2 with the A* drive (D9). C19 / v2 / d9 arrays.
  - C21-5: self-homing checkpoint (seed 0) + home + oracle2 (35242286 + refill).
- **All 3 steps (95% Wilson; paired = same scenes):**
  - cab: 3D 72/248 = 29% [24, 35] vs sentence 28/250 = 11% [8, 16]; paired 54 gained / 10 lost, sign test p = 2e-8. Per step, 3D vs sentence: step 1 243/248 vs 200/250; step 2 after a pass 129/243 = 53% vs 61/200 = 31%; step 3 after a pass 72/129 = 56% vs 28/61 = 46%.
  - fix: 3D 9/94 vs sentence 7/94 (7/5, n.s.). The fix chain's step 1 (faucet) is 47/94 for 3D vs 53/94 for the sentence, and step 3 (drawer) 9/35 vs 7/20.
  - Self-homing checkpoint + oracle2: cab 36/250 (vs 28; 19/11, p = 0.20), fix 7/94 (= 7), sink 13/180 (vs 4/180; 11/2, p = 0.02).
  - Scene restore (CONTROL): cab 0/235 = home 0/235, fix 0 vs 1, sink 2 vs 2 (no change). Step 1's side effects do not explain the seam loss; research C19-4 prediction (40-48% homed step 2) missed.
  - A* path (D9): cab 26/250 vs straight 28/250 (9/11), fix 3/94 vs 7/94 (1/5). No gain; research D9 prediction missed.
- **Reading.** With base placement solved by an oracle, the command format is the biggest chain lever found so far: 3D point-map commands lift full cab chains from 11% to 29% by improving every step. The remaining caveats: perfect per-step points, oracle base pose, one seed of the 3D policy. Restore and path planning are closed.

## Tue Dec 01 01:47 - D26: why the fix chain's drawer step fails with the 3D policy
- **Data.** D17 fix rows (3d_all18 240k, oracle2 base, perfect points), 35 chains reached step 3 (open drawer); 9 passed. Compared with D8 (sentence 300k, drawer alone at its oracle2 pose, 55/71 = 77% when the drive arrived).
- **Result.** All 35 step-3 drives reached their goal by odometry (0 capped). But the drawer ended at a median 0.57 m sideways from the robot (forward 0.56 m, yaw -87 deg) against 0.49 m in D8's step-alone runs and 0.46 m in the demos; the 9 chain successes sit at 0.49 m, the 26 failures at 0.57 m. The sentence policy's chains show the same 0.57 m (7/20 pass).
- **Reading.** Research prediction (over half capped drives or door contact) missed on capped drives (0/35); door contact is not logged, so it stays a hypothesis for the 8 cm sideways bias (the open cabinet door from step 2 sits beside the drawer). The fix chain's drawer step fails on base placement accuracy, not on the policy or the drive's reach. Next one-change test: a base correction at the drawer seam (drive to the demo offset measured on the drawer itself after arrival, or a lateral-tolerance check before handing over).

## Tue Dec 01 01:57 - Interim D15 (50k) and D24
- **D15 interim, 18 tasks x 50, seeds 1000-1049, at 50k steps (watcher scoring; some cells partial):** sentence_pm (xyz point-map image + sentence, no 3D target) 160/738 = 22%; sentence with color images 333/900 = 37%; 3D point map + 3D target 280/635 = 44%. Depth-only images with a sentence do worse than color with a sentence: without color the sentence cannot pick out its object (pick-place tasks 0-8/50). So the 3D policy's gain looks like the 3D target, carried by the point map, not the depth image alone. Interim: read again at 100k and 150k.
- **D24 (sam3_ball: SAM 3 for the fixture + 6 cm 3D ball around the grasp point; 3D + mask policy, all-new):** drawer 28/50 (plain 28, oracle 36), microwave 7/50 (oracle 7), pick-place 2/39 so far (plain 18/50, oracle 20/50). Research prediction (pick-place back to plain +-4) missed. A snapshot shows SAM 3's "cabinet" keeping a lower cabinet beside the robot as well as the target, which the oracle mask hides; leading hypothesis: the extra visible cabinet draws the place motion. Not tested.

## Tue Dec 01 01:58 - D28: the fix-chain drawer offset comes from the arrival tolerance
- **Diagnosis (D17 fix rows, 35 reached step 3).** Drives to the drawer are bimodal: 19-38 steps end with the drawer at 0.49 m left, yaw -90 deg (9/13 pass); 150-195 steps end at 0.57 m left, yaw -87 deg (0/22 pass). Every drive stopped at nav_err 0.043-0.050 m, the edge of navigate's 5 cm / 0.03 rad window; the long ones arrive from the far side with about 3 deg of yaw, which at 0.6 m moves the fixture 3 cm more: 8-11 cm off the demo offset. Not the side cluster (all chose 0.60/0.46), not odometry (simulator base pose).
- **Fix (one change).** RUA_NAV_TOL="0.02,0.01" for seam drives; the speed floor's tolerance scales with it (the base barely moves below about 0.3 of full speed, so a 4 cm floor tolerance would stall inside a 2 cm window). Local check (cab drawer alone at its oracle2 pose, seeds 2003-2010): unblocked drives converge (seed 2009: 1.8 cm in 32 steps, pass); blocked drives still cap as before (4/5, 13-35 cm).
- **Rerun submitted (matched pair, fix chain, seeds 2000-2394):** 3d_all18 240k and sentence 300k, oracle2, RUA_NAV_TOL=0.02,0.01. Research prediction: 3D fix all-3 9/94 -> 16-26/94; step 3 given 2 from 26% to 45-60%.

## Tue Dec 1 02:06: D3 result at 30k (100 eps per skill)
- control narrow4_mg_ft30k: cabinet 88, drawer 86, pick-place 43, faucet 82. top-up narrow4_mg_ppmg2k_ft30k: 89, 86, 48, 77. Base 150k: 89, 85, 40, 78.
- Pick-place top-up minus control: +5 (95% CI -9 to +19, z = 0.71, p = 0.48). Faucet -5 (inside noise). Prediction (55-65% pick-place) missed: 4x MimicGen pick-place data adds at most a few points.
- **Reading.** The pick-place plateau (40-48% from 120k on, and after 30k more steps with 4x data) is not a data-count limit. Next candidates, by cost: failure classes on these 100 episodes (grasp miss vs wrong object vs drop vs place miss; D12's failures.py with --save-traj), then a change aimed at the dominant class. D3 is closed.

## Tue Dec 1 02:07: 18-task 3D point map + masked training (fsc_points_3d_dist_mask_all18; owner session 1f48977e)
- **Why.** On the 3 smoke tasks, 3D + masked training with oracle test masks kept 0.77 of target in all-new kitchens vs 0.62 plain (63 vs 51/150, paired 19/7, p 0.03; journal Dec 01 ~00:15). Does it hold for the 18-task policy?
- **Run.** fsc_points_3d_dist_all18 args with one change, --mask-dir $SCR/masks --mask-frac 1.0 (masks for demos 0-249 of all 18 tasks, checked), and --steps 150000 (compared with the base at its 150k save). Job 35300465, pool B.
- **Scoring.** Watcher: 18 tasks on target. Waiter 35300466: 3 smoke tasks x 50 eps on all_new, --mask oracle and plain, at 150k (NOTE mask_{oracle,plain}_all_new_3dmask_all18_150k). Matched base: waiter 35300599 does the same for fsc_points_3d_dist_all18 ckpt_0150000 (NOTE ..._3d_all18_150k), which had no all_new mask scoring.
- **Prediction.** all_new, oracle masks: masked 18-task 50-58/150 vs base 40-47/150 (base plain all-new about 53/150 on seed 0 of the 3-task run; 18-task numbers unknown). Target within 3 points of the base 18-task score at 150k.

## Tue Dec 01 02:46 - D31: where perception-based base placement loses the 3D cab chain (D27a, partial)
- **Data.** D27a: 3d_all18 240k, perfect per-step points, base placed by gated_home_base_seen2 (pointer + depth, no simulator), cab chain, 94 valid scenes so far (seeds 2000-2394 running). All 3 steps 7/94 = 7% (oracle2 base: 72/248 = 29%).
- **Where chains stop.** Step 1 (open cabinet) 3; step 2 (pick-place, no base move) 45; step 3 (drawer) 39. At the drawer step: fixture not found 12; drive capped 12; drive arrived 15. Seen goal vs the oracle2 goal (where defined): median 17.2 cm and 5.6 deg; 20 of 27 above 8 cm, 23 of 27 above 3 deg. Drawer steps that passed had a median goal error of 7.2 cm.
- **Reading.** Research prediction (mostly the drawer step with error > 8 cm or > 3 deg) hit. With the 3D policy the chain loss under perception is the drawer's base goal: finding the drawer (12 misses), reaching the pose (12 capped), and its accuracy (17 cm / 5.6 deg vs the ~8 cm the step tolerates). The pick-place losses at step 2 are the policy's, not perception's.

## Tue Dec 01 03:07 - D28 b/c/d: the arm homing after a long drive moves the base; re-driving cannot fix it
- **Probes (3d_all18 240k, fix chain, oracle2, 16 seeds: 12 long-drive, 4 short-drive; new columns off_after_nav, off_after_home).**
  - Default settings: after a long drive (150-170 steps) the drawer sits at 0.52 m left / -88.9 deg; after the arm homing that follows, 0.58 m / -86.8 deg. After short drives (20-30 steps) homing changes nothing (0.49 m / -90).
  - Re-drive after homing (RUA_NAV_REDRIVE), 5 cm window: the base is still inside the window, the second drive is 6 steps, nothing changes (0.58 m / -86.1).
  - Re-drive + 2 cm / 0.01 rad window: first homing leaves 0.535 m / -87.6; the second drive (13-18 steps) reaches its goal, and the second homing leaves 0.545 m / -86.5. The step-3 drawer passes 1/12 long-drive seeds.
- **Reading.** Every arm homing after a long drive turns the base about 3 deg and shifts it 5-6 cm; the drive's own pose readings agree (sim.state16 and obs come from the same keys), so this is the base moving during arm-mode steps, not a measurement mismatch. Likely the arm sags during long base-mode drives and the large homing move pushes the base, which is not held in arm mode (not confirmed). Re-driving cannot converge because each homing disturbs the base again. Candidate fixes (not run): home the arm with small steps while re-checking the base; hold the arm during drives; or drive last and skip the second homing when the arm is still near home.
- **Status.** D30's condition (drift gone) is not met; asked the research agent before launching.

## Tue Dec 01 03:17 - Sink chain: 3D 28% vs sentence 2% (D25a / D17 setup)
- **Run.** fsc_points_3d_dist_all18 240k, per-step perfect 3D points, oracle2 base, Cartesian homing at seams, sink chain (faucet on, pick from sink to counter, open cabinet), seeds 2000-2394, 180 valid scenes (35295365). Sentence 300k + oracle2 on the same scenes (C19/v2 rows).
- **Result (95% Wilson).** All 3 steps: 3D 50/180 = 28% [22, 35] vs sentence 4/180 = 2% [1, 6]; paired 47 gained / 1 lost, sign test p = 3e-13. Steps: faucet 117/180 vs 103/180; pick-place after a pass 55/117 = 47% vs 28/103 = 27%; open cabinet after a pass 50/55 = 91% vs 4/28 = 14%.
- **Reading.** Research prediction (sink 8-14%) missed high. The sentence policy almost never opens the cabinet after the pick-place, even with the base at its demo pose; the 3D policy, told where the cabinet door is, does 91% of the time. With the cab chain (29% vs 11%), the 3D command is the largest chain lever on 2 of 3 chains; fix stays limited by the homing-moves-the-base issue (journal D28 b-d). One seed of the 3D policy (seed 1 cab at 100k: 45/204 = 22% so far).

## Tue Dec 1 03:38: matched base for fsc_points_3d_dist_mask_all18 (all_new, 3 smoke tasks x 50)
- fsc_points_3d_dist_all18 ckpt_0150000 (no masks in training): plain 66/150 (drawer 35, pick-place 26, microwave 5); oracle masks at test 3/150 (2, 0, 1).
- The 3/150 is the expected collapse of a policy never trained on masked images (masked inputs are out of distribution), not an eval bug: the same mask path gave 63/150 on the masked 3-task run.
- **Prediction revised.** The bar is base plain 66/150, not 40-47 (my 02:07 guess was too low). Masked 18-task at 150k, oracle masks: 68-80/150; plain images: 55-68/150. Microwave is the weak task in all-new kitchens for both (5/50 here).

## Tue Dec 01 03:38 - D32 and D33 results
- **D32 ("drive last" seam rule, fix chain, 3d_all18 240k, oracle2; 26 seeds reached step 3, 35307278).** Short drives (20-40 steps): drawer step 7/7, arm 0.4-0.6 cm from home at step start. Long drives (150-190 steps): 0/19; after the drive the arm is 24.5-24.9 cm / 36-39 deg from home, so the rule homes and re-drives once (60 steps), and the re-drive moves the arm out again: at step start the gripper is 39 cm (joint distance about 1.5 rad) from home, while the drawer sits at 0.58/0.51 m, yaw -89 (close to the short-drive 0.57/0.49/-90). Research prediction (25/30 within 2 cm, step 3 40-60%) missed.
- **Root cause of the fix seam.** The arm is not held while the base drives: a long drive moves it 25-39 cm. Home after the drive and the homing pushes the base (5-6 cm, 3 deg; D28b-d); drive after homing and the arm leaves home again. Every ordering leaves either the base or the arm wrong. Fix: hold the arm during drives (not done yet).
- **D33 (sink chain, the 28 seeds where the sentence chain reached step 3, rerun with fixture_vis and end_nearest; 13 reached step 3 again for the sentence policy, 14 for 3D).** Sentence: open cabinet 2/13; in 10 of 11 failures the gripper ends nearest the target cabinet (1 another cabinet, 0 the earlier step's fixture). 3D: 14/14. The target cabinet's centre projects outside both arm cameras (left, right) at step-3 start in every episode, for both policies. Research prediction (most end at the wrong cabinet) missed: the sentence policy goes to the right cabinet but cannot finish without seeing it; the 3D point gives it the location the cameras do not.

## Tue Dec 01 03:59 - D34 probe: holding the arm during the drive does not keep it home
- **Probe (fix chain, 3d_all18 240k, oracle2, long-drive seeds, RUA_DRIVE_ARM_HOLD=k: 4 arm-mode homing steps every k drive steps).** k = 5: 11 seeds, arm after the drive 37.8-40.7 cm / 6.0-6.3 deg from home, step 3 0/11; k = 20: 12 seeds reaching step 3, 37.1-39.0 cm / 6.5-6.7 deg, 0/12. Without the hold (D32): 24.5-24.9 cm / 36-39 deg. The first (short) drive leaves the arm within 1 cm in every seed.
- **Reading.** The hold removes the rotation drift (37 -> 6 deg) but the position error grows (25 -> 40 cm): the homing steps cannot pull the gripper back, so something holds it away from home. These long drives go from the cabinet opened in step 2 to the drawer, past the open door; the leading hypothesis is that the arm is in contact with the open door (or the counter) during the drive, which would also explain why homing afterwards pushes the base. Not tested: needs a contact log (robot geoms vs fixture geoms) during the drive. Research prediction (arm within 2 cm in 18/22) missed.

## Tue Dec 01 04:20 - D34b: the open cabinet door drags the arm during long seam drives
- **Run (fix chain, 3d_all18 240k, oracle2, RUA_DRIVE_CONTACTS=1, 5 long-drive + 2 short-drive seeds; 35310818).** Long drives (154-178 steps): the arm touches cab_1_left_group_left_door (the door opened in step 2) for 149-176 drive steps and the gripper for 18-37, in 5/5; arm 24.5-24.7 cm from home after the drive. Short drives (21-22 steps): no contacts, arm 0.5-0.6 cm. Research prediction (contact in 4-5 of 5, 0 of 2) hit.
- **Next (one change, D34c):** RUA_DRIVE_TUCK: before any seam drive, move the gripper to the home pose shifted 15 cm back and 20 cm up (base frame, same rotation), drive, then home as before. Probe on the same 7 seeds with contacts logged (35311661), then the 22 long-drive seeds, then the matched fix-chain rerun for both policies.

## Tue Dec 01 04:51 - D34c: tucking the arm low before seam drives clears the door
- **Probe (fix chain, 3d_all18 240k, oracle2, 7 seeds: 5 long-drive, 2 short; contacts logged).** Tuck high (home pose -15 cm x, +20 cm z): the gripper still drags on the open door (163-290 drive steps), long-drive step 3 1/5. Tuck low (-10 cm x, -25 cm z; 35312264): no contacts in any drive; the former long drives take 38-41 steps (the length came from the arm caught on the door); the drawer ends at 0.57/0.49 m, -90 deg in every seed; all 3 steps pass in 5/5 former long-drive seeds and 1/2 short ones (6/7).
- **Full matched rerun submitted (seam-rule change: tuck low before seam drives; fix chain, seeds 2000-2394, oracle2):** 3D 240k and sentence 300k.

## Tue Dec 01 05:23 - Red flag: sentence seeds 1-2 score 20 points below seed 0
- **Data (target, 18 tasks x 100, seeds 1000-1099).** fs_mse_sentence_all18 seed 0 300k 921/1800 = 51% (Nov 28 code; same-code rescore Dec 1: 451/900 = 50%); seed 1 300k 560/1800 = 31%, seed 2 300k 558/1800 = 31% (Nov 29 code 24c1267f); seed 0 150k 430/900 = 48%, seed 1 150k 250/900 = 28%.
- **Training.** Same arguments (save interval aside), world size 1, same sample count; but final train loss 0.0247 (seed 0, code b180b55-dirty) vs 0.0331 and 0.0327 (seeds 1-2, code d0bc82c and 26c4445). Training code differed between the runs (seed 0's tag is a dirty first-commit tree, so the exact diff is unknown).
- **Reading.** A 20-point seed gap together with a 34% higher train loss points to a code change in the training path between seed 0 and seeds 1-2, not seed noise. Every sentence-vs-3D comparison so far uses seed 0. Test: sentence seed 1 retrained on current code (queued as fs_mse_sentence_all18_seed1_v2, 150k, research D38-1). If it matches seed 0 (about 48% at 150k, loss near 0.025), the Nov 29 seeds are from a bad code period; if it matches 31%, seed variance is large and the 3D-vs-sentence claim needs per-seed reporting.

## Tue Dec 01 05:24 - D39: training-code provenance of the compared runs
- **Commit tags are not usable.** Code reaches Bouchet by rsync; config.json's code_commit is the cluster checkout's git HEAD plus "-dirty", not the code that ran (every run since Nov 30 says be9e099f-dirty; sentence seed 0, points_2d and kv_text all18 say b180b55-dirty, the repo's first commit). No run saved a diff. The code a run used can only be bounded by its start time against the Mac's git log.
- **Runs (start time, mean train loss over steps 140-150k and 290-300k, 500 logged rows each):**
  - sentence s0 (Nov 27 16:57): 0.0745 / 0.0286; s1 (Nov 29 03:49): 0.0849 / 0.0363; s2 (Nov 29): 0.0883 / 0.0384. Target scores: 51%, 31%, 31%.
  - points_2d all18 (Nov 27, same era as s0): 0.0873 / 0.0378; kv_text all18: 0.0867 / 0.0365.
  - 3D all18 s0 (Nov 30 07:06): 0.0950 / 0.0405; s1 (Nov 30 16:28): 0.1320 at 140-150k.
  - config.json: 3D s0 vs s1 identical except seed; sentence s0 vs s1 differ only in save_every and unused defaults (depth_noise, mark_radius, name_dropout, noise_per_episode); same n_samples (2,231,347).
- **Training-path changes on the Mac between the 3D pair (Nov 30 07:06 -> 16:28):** only 61c824db (dataset returns an unused "masked" key; point-map masking applies only with --mask-dir). Nothing that changes data, normalization, augmentation or the LR schedule. Between sentence s0 (Nov 27) and s1 (Nov 29) the history is too long to bound without the dirty diff.
- **Reading.** No identified code change explains it. Sentence s0 is the low-loss outlier among the same-era runs (points_2d, kv_text at 0.037 like sentence s1-s2), and 3D s0 is low against 3D s1 with identical code and config: seed 0 looks favourable in both formats, which would make the 3D-s0 vs sentence-s0 pair a same-seed pair (fair) but leaves the seed spread large. Research prediction (one concrete change) not supported. Cleanest test: retrain sentence seed 0 on current code (same seed, new code): if it lands at about 48% at 150k, code is fine and the spread is seed; if at about 28%, code changed. Proposed as D39b (1 GPU, 150k).

## Tue Dec 01 05:25 - D39b launched; what --seed controls in policy/train.py
- **D39b:** fs_mse_sentence_all18_seed0_v2 (seed 0, current code, 150k, 18 tasks; job 35316274) replaces the masked-3D seed 1 (cancelled before start, STOP file). Its config now carries code_hash (sha256 of policy/*.py and dem/*.py, commit on command-format-study), the first run with usable code provenance. Research prediction: 44-50% (seed spread, not code). sentence_seed1_v2 (35316185) runs alongside.
- **What the seed sets.** torch.manual_seed / np.random.seed once at start: the initial weights of every non-pretrained module (the vision tower and the language encoder load pretrained weights; the action head and the projection layers start from the seed) and the DataLoader's shuffle order (torch.Generator seeded with seed + step, re-seeded on resume). Nothing else: there is no seed-dependent train/val split or demo subset (these runs use every demo, no --episodes-json; evaluation seeds 1000-1099 are fixed), and the dataset's per-sample randomness (point noise, name dropout, masking, paraphrase) uses unseeded generators, unused for sentence runs anyway. Research prediction (the seed picks a split or subset) not supported.
- **Reading.** With init and data order the only seed effects, a 20-point spread at 300k would be unusual but not impossible for a 2.2M-frame, 18-task run with a randomly initialized head; D39b decides between that and an untraced code change.

## Tue Dec 01 05:46 - D36: 18 tasks in all-new kitchens, 3D 51% vs sentence 24% (seed 0 pair; journal only until D39b)
- **Runs (same commit, current code at eval; checkpoints: 3d_all18 150k, sentence 300k, both seed 0; trained on different dates, see D39).** RUA_SCENES=all_new, 18 tasks x 50, seeds 1000-1049, perfect 3D points for 3D.
- **Result (paired on 899 episodes).** 3D 460/899 = 51% [48, 54] vs sentence 219/899 = 24% [22, 27]; 289 gained / 48 lost, sign test p = 4e-43. Without NavigateKitchen: 428/849 vs 217/849 (50% vs 26%). 3D is ahead on 16 of 18 tasks (CloseBlenderLid 0 vs 0; SlideDishwasherRack 29 vs 27); largest gaps on pick-place (CounterToStove 26 vs 4, SinkToCounter 28 vs 9, DrawerToCounter 18 vs 5) and CoffeeSetupMug (22 vs 4).
- **Kept vs target (same tasks, seeds 1000-1049).** 3D 150k: target 581/850 (17 tasks) -> all-new 460/900; sentence: target 451/900 -> all-new 219/898. Share kept roughly 0.75 for 3D vs 0.49 for the sentence.
- **Reading.** Research prediction (3D 38-48%, sentence 20-28%) hit for the sentence, missed slightly high for 3D. Not in findings yet: the pair is seed 0 vs seed 0 but trained on different dates; D39b (sentence seed 0 retrained on current code) decides whether it can be stated as a same-code result.

## Tue Dec 01 06:17 - D37 fix chain complete: tucking the arm before seam drives triples it
- **Runs (fix chain, seeds 2000-2394, 94 valid scenes, oracle2 base, perfect per-step points for 3D; seam rule = home, tuck low (home -10 cm x, -25 cm z), drive, home).** 3d_all18 240k and sentence 300k (35314582-3); no-tuck reference = D30 (same checkpoints, default seam).
- **All 3 steps.** 3D with tuck 31/94 = 33% [24, 43] vs 3D without tuck 10/94 = 11% (same policy, same code: paired 26 gained / 5 lost, p = 0.0002). Sentence with tuck 15/94 = 16% (3D vs sentence: 25 / 9, p = 0.009). 3D seen2 (perception base) with tuck 4/94.
- **Steps (3D tuck / sentence tuck / 3D no tuck).** Faucet 47 / 56 / 48; open cabinet after a pass 35/47 / 20/56 / 40/48; drawer after a pass 31/35 = 89% / 15/20 / 10/40 = 25%. Drive contacts remained in 4/94 3D-tuck rows.
- **Reading.** Research D37 prediction for 3D fix (25-40%) hit; sentence (8-15%) at the edge (16%). The fix chain's drawer step was lost to the arm dragging on the door opened in step 2; with the arm tucked low the drawer passes 89% of the time after a pass.

## Tue Dec 01 06:46 - D42: where perception base placement (seen2) loses the fix and sink chains (D37, tuck rule)
- **Fix (94 scenes, 3d_all18 240k, perfect points, seen2 base): all 3 steps 4/94.** Stops: faucet (step 1, no base move) 47; open cabinet (step 2) 29: cabinet not found 19, drive capped 2, arrived 8 (goal error median 15.7 cm / 5.1 deg); drawer (step 3) 14: not found 7, capped 4, arrived 3 (median 94 cm: the wrong drawer). Passed cabinet steps: goal error median 4.7 cm.
- **Sink (173 scenes so far): all 3 steps 21/173.** Stops: faucet 60, pick-place (no base move) 69, open cabinet (step 3) 23: not found 7, capped 4, arrived 12 with goal error median 19.7 cm / 8.0 deg. Passed cabinet steps: 3.0 cm.
- **Cab (170 so far, as D31): all 3 23/170;** drawer step losses 56: not found 21, capped 14, arrived 21 (15.3 cm / 9.1 deg); passed 5.5 cm.
- **Reading.** Research prediction: sink loses at the cabinet step with goal error (hit); fix loses at the drawer with error > 8 cm (missed: the fix chain loses mostly at the cabinet step because the pointer does not find the cabinet, 19/29). Across chains, perception's base goal fails three ways: not finding the fixture (7-21 per chain), drives that cannot reach the pose (4-14), and goals off by 15-20 cm / 5-9 deg where 3-6 cm passes.

## Tue Dec 01 06:48 - Not-found cases of seen2: target in view or not (D37 seen2 rows, fixture_vis at step start; grading only, no occlusion test)
- Fix step 2 (cabinet): not found 19, target centre outside both arm cameras in 19/19. Sink step 3 (cabinet): 7/7 outside. Fix step 3 (drawer): 5/9 outside, 4/9 inside. Cab step 3 (drawer): 4/22 outside, 18/22 inside.
- Reading: research prediction (mostly out of view) holds for cabinets (26/26) but not for the cab drawer (18/22 in view: the pointer misses a visible handle). The robot is already facing the fixture's side after homing, so for wall cabinets the likely cause is height (above the cameras' vertical field of view at 0.5-0.6 m), which a yaw look-around would not fix; backing off or a pitched look would. The pointer peaks were not logged; next single change should be chosen per fixture type.

## Tue Dec 01 06:57 - D40 seed 1 row; D37 sink complete
- **D40 (target, 18 tasks x 50, seeds 1000-1049, perfect points for 3D).** 3D seed 1 at 150k: 549/900 = 61% [58, 64]; sentence seed 1 at 150k: 250/900 = 28%; at 300k: 280/900 = 31%. Seed 0: 3D 150k 581/850 (68%, 17 tasks) vs sentence 150k 430/900 (48%). The gap per seed pair: seed 0 about +20 points, seed 1 +33 (150k vs 150k). 3D seed 2 still training (150k in a few hours). Journal only (D39: the pairs were trained on different dates).
- **D37 sink complete (tuck rule, seeds 2000-2394, 179-180 valid).** 3D oracle2 50/180 = 28% (= no-tuck 50/180); 3D seen2 21/179 = 12%; sentence oracle2 4/179 = 2%. The tuck does not change the sink chain (its drives do not pass an open door).
- **D41 partial (all-new, seed 1):** 3D 150k 338/725 = 47%; sentence 300k 13/212 = 6%.

## Tue Dec 01 07:18 - D35/D43a tuning (seeds 7000-7059 only)
- **Snap (RUA_SEEN2_SNAP, facing rounded to the start heading's 90-deg grid).** Goal error vs the oracle2 goal, median: cab 10.9 cm / 9.3 deg -> 7.3 cm / 5.7 deg (40 vs 38 scenes); fix 5.5 / 5.1 -> 8.7 / 2.2 (18 each). All 3: cab 10/40 vs 10/38; fix 0/18 vs 1/18. Yaw drops, chains do not move yet.
- **Back-off (RUA_SEEN2_BACKOFF 0.2/0.3/0.4 m) for not-found cabinets.** Triggered 4 times per setting on the fix chain; found the cabinet once (0.2 m), never at 0.3 or 0.4. Sink: triggered once.
- **Why not found.** Logged top pointer peaks for not-found cases: in fix seeds 7024, 7032, 7052 the strongest peak is on the target cabinet (cab_1_left_group, z 1.58-1.59 m, near the right camera's top edge, v 25-29), but seen2's cabinet gate drops cameras with visibility below VIS_MIN = 0.5 (drawers use VIS2_MIN = 0.02; the map mode, tuned on 7000+, uses 0.02 for cabinets too). Other not-found peaks land on counters, a soap dispenser, a light switch.
- **Next probe (one change):** RUA_SEEN2_CAB_VIS = 0.02 (cabinet gate as the map mode), no back-off, no snap; fix + sink, seeds 7000-7059 (35320889).

## Tue Dec 01 07:38 - D43c: tuned and frozen
- **Tuning (seeds 7000-7059, 3d_all18 240k, seen2 + tuck; all 3 steps).** Default gate: fix 0/18 (cabinet not found 7). cab_vis 0.02: fix 1/18 (not found 2), sink 7/25. cab_vis 0.02 + snap: fix 2/18 (not found 2), sink 9/25. Frozen: RUA_SEEN2_CAB_VIS=0.02 + RUA_SEEN2_SNAP=1 (11 vs 8 passes; snap adds one change but wins).
- **Test submitted:** cab, fix, sink seen2 + tuck, seeds 2000-2394 (NOTE d43c_seen2_cabvis_snap_3d_240k). Wrong-fixture picks to be reported from seen_fx_cm / nf_peak.

## Tue Dec 01 07:49 - D37: the paper's chain table (one seam rule: home, tuck low, drive, home)
- **Setup.** Chains cab / fix / sink, seeds 2000-2394 (valid 250 / 94 / 180), one commit; 3d_all18 240k with per-step perfect 3D points; sentence 300k (both seed 0). Base: oracle2 (simulator, side-matched demo offset) or seen2 (pointer + depth; perception). Cartesian homing and the low tuck (home -10 cm x, -25 cm z) at every seam.
- **All 3 steps (95% Wilson; sentence cab 235/250 rows at writing):**

| chain | 3D + oracle2 base | sentence + oracle2 base | 3D + seen2 base (perception) |
|---|---|---|---|
| cab | 75/250 = 30% [25, 36] | 30/235 = 13% [9, 18] | 33/249 = 13% [10, 18] |
| fix | 31/94 = 33% [24, 43] | 15/94 = 16% [10, 25] | 4/94 = 4% [2, 10] |
| sink | 50/180 = 28% [22, 35] | 4/180 = 2% [1, 6] | 21/180 = 12% [8, 17] |

- **Paired.** 3D vs sentence (oracle2): cab 46 / 6 (p = 1e-8), fix 25 / 9 (p = 0.009), sink 47 / 1 (p = 3e-13). 3D with perception base vs sentence with oracle base: cab 22 / 20 (n.s.), fix 2 / 13 (p = 0.007), sink 20 / 3 (p = 5e-4).
- **Ablation row (D30, no tuck):** 3D oracle2 cab 72/237, fix 10/94, sink 50/180 (the tuck only changes fix).
- **Reading.** Research D37 predictions: 3D oracle2 cab 30-38 (30, hit), fix 25-40 (33, hit), sink 27-33 (28, hit); sentence cab 11-16 (13, hit), fix 8-15 (16, edge), sink 2-5 (2, hit); 3D seen2 cab 12-20 (13, hit), sink 18-25 (12, missed low). Seed 0 pair (sentence seeds 1-2 are weaker; D39). Perception base placement (D43c tuned version) is running on the same seeds.

## Tue Dec 01 07:49 - D41: all-new kitchens, seed 1 pair (journal only, D39 rule)
- 18 tasks x 50, seeds 1000-1049, RUA_SCENES=all_new: 3D seed 1 150k 394/900 = 44% [41, 47] vs sentence seed 1 300k 93/900 = 10% [8, 13]. Seed 0 pair: 51% vs 24%. Research prediction (3D 40-50, sentence 12-20): 3D hit, sentence missed low.

## Tue Dec 1 08:18: fsc_points_3d_dist_mask_all18 at 50k, target (18 tasks x 50) and a seed check
- Masked 18-task 3D at 50k: 257/900 (29%). Against seed 0 of the unmasked run (only 12 tasks scored at 50k) it looked 20 points worse (148 vs 270 of 600 on those 12). Checked before believing it (surprise over 15 points):
  - Against unmasked **seed 1** at 50k, all 18 tasks: 257 vs 292/900 (-4 points), mixed per task (losses OpenCabinet 7 vs 27, faucet 10 vs 21, dishwasher 9 vs 20; gains toaster pick-place 25 vs 16, TurnOffStove 11 vs 4, coffee 20 vs 14).
  - On the 12 tasks seed 0 has: seed 0 270, seed 1 150, masked 148. Seed 0 and seed 1 differ only in --seed (args diffed) and were scored with the same eval settings (perfect commands, clean depth, seeds 1000-1049). So at 50k the 18-task 3D recipe has a seed spread of 120/600; seed 0 is the outlier.
  - Masks are not broken: the same masks gave 942 and 928/1800 on target for the masked sentence fine-tunes, and the 3-task 3D masked run at 20k scored 80/39/37 vs 85/35/34 unmasked.
- **Reading.** No evidence yet that masked training costs target skill; a single unmasked seed is not a usable reference at 50k. For the 150k all_new comparison I added the matched cells for unmasked seed 1 (waiter 35323659, NOTE mask_{oracle,plain}_all_new_3d_all18_seed1_150k), so the masked run is compared with two unmasked seeds (seed 0 plain 66/150).

## Tue Dec 01 08:19 - D39 note: seed spread in the 3D policy too (from df's masked-run comparison, journal c859c984)
- fsc_points_3d_dist_all18 seed 0 vs seed 1 (identical args and code era) at 50k, on the 12 tasks seed 0 has scored: 270/600 vs 150/600. At 150k: seed 0 581/850 (68%) vs seed 1 549/900 (61%). The two seeds converge late, so the early spread is large and narrows. Same pattern as the sentence seeds (they separate only after ~100k on loss); supports seed spread over a code change, pending D39b.

## Tue Dec 01 09:11 - D39b (early, 50k): the sentence seed gap is seed spread, not code
- **Target, 18 tasks x 50, seeds 1000-1049, at 50k.** Sentence seed 0 original 333/900 = 37%; seed 0 retrained on current code (seed0_v2, code_hash in config) 309/733 so far; seed 1 original 225/900 = 25%; seed 2 original 161/900 = 18%; seed 1 retrained 50/155 so far.
- **Paired.** Seed 0 original vs seed 0 retrained on 756 shared episodes: 297 vs 313 (88 / 104 discordant, identical outcome on 564 = 75%). Seed 0 vs seed 1 original on 900: 333 vs 225, identical on 630 = 70%.
- **Reading.** Same seed on current code reproduces seed 0's score (slightly higher), so no training-code change explains the gap: the 18-task sentence policy has a large seed spread (at 50k: 37 / 25 / 18%; at 300k: 51 / 31 / 31%). Research prediction (D39b 44-50% at 150k: seed spread, not code) consistent so far; final read at 150k (~14:00). Consequence: 3D vs sentence must be reported per seed and as a mean over 3 seeds, not seed 0 alone. Per seed so far (target, 18 x 50): 3D s0 68% (200k) / s1 61% (150k) / s2 pending; sentence s0 51% / s1 31% / s2 31% (300k).

## Tue Dec 1 09:17: unmasked 3D 18-task seed 1 at 150k, all_new (3 smoke tasks x 50)
- Plain 54/150 (drawer 26, pick-place 26, microwave 2); oracle masks 1/150 (untrained on masks, expected). With seed 0 (66/150 plain, 3/150 oracle) the unmasked reference is 60/150 (two seeds, range 54-66).
- Bar for fsc_points_3d_dist_mask_all18 at 150k: oracle masks must beat about 66/150 (the better seed) to count as a gain; prediction stays 68-80/150 oracle, 55-68 plain. Microwave is near zero in all-new kitchens for both unmasked seeds (5, 2 of 50).

## Tue Dec 01 10:02 - D43c result: tuned perception base placement (cabinet visibility gate 0.02 + facing snap), tuck rule
- **Runs.** 3d_all18 240k, perfect per-step points, seen2 base with RUA_SEEN2_CAB_VIS=0.02 and RUA_SEEN2_SNAP=1 (tuned on seeds 7000-7059 only, frozen), seeds 2000-2394 (35322037). Untuned reference: D37 seen2 rows (same checkpoint, seeds, seam rule).
- **All 3 steps, paired on the same scenes.** Sink 39/180 = 22% vs 21/180 (25 gained / 7 lost, p = 0.002). Fix 8/94 vs 4/94 (6 / 2, p = 0.29). Cab 37/246 vs 33/246 (18 / 14, p = 0.60).
- **Not found (seam drives).** Fix 5 vs 28, sink 0 vs 8, cab 36 vs 37 (cab's misses are drawers, untouched by the cabinet gate).
- **Wrong-fixture check (seen point > 30 cm from the step fixture's centre; crude: a wide cabinet's handle can sit 30 cm from its centre).** Fix: 33 of 65 finds tuned vs 12 of 37 untuned, so most of the 28 extra fix finds are far from the target and the 0.02 gate likely admits other cabinets there; sink 12/55 vs 10/38; cab 66/89 vs 62/93.
- **Reading.** Research predictions: sink 15-22% (22, hit), fix 12-22/94 (8, missed low: the faucet step and wrong cabinets), cab unchanged +-3 (hit). The tuned gate recovers the sink chain's out-of-view wall cabinets; the fix chain gains finds but not chains.

## Tue Dec 01 10:12 - D44: bringing the gripper near the target does not explain the 3D gain
- **Run.** Sentence 300k (seed 0) with a scripted pre-grasp move first: gripper driven (Cartesian, home rotation, at most 150 steps) to 8 cm short of the perfect grasp point along the line from the home pose, then the policy runs with its sentence (rest of the horizon). 4 tasks x 50, seeds 1000-1049 (35332544). Compared with the same seeds: sentence 300k alone (D14 rescore) and the 3D policy 200k.
- **Result (waypoint + sentence / sentence / 3D):** OpenDrawer 0 / 33 / 42; TurnOnMicrowave 0 / 27 / 28; PickPlaceCounterToCabinet 22 / 21 / 32; PickPlaceCounterToStove 5 / 8 / 31 (of 50). Pre-grasp move: pick-place poses reached (local check: 0.6 cm in 26 steps); drawer poses stall 4-5 cm off (low side handle at the home rotation).
- **Reading.** Research prediction hit: a waypoint start pushes the sentence policy out of its training zone (drawer and microwave 0/50) and adds nothing on pick-place (22 vs 21, 5 vs 8), while the 3D policy is +11 and +23 on the pick-places. The 3D command's gain is not just "start near the target".

## Tue Dec 01 10:23 - D43b scoping: cab-chain drawer misses are identity errors, not visibility
- From the D43c cab rows' logged pointer peaks (36 drawer steps not found): the pointer's strongest peak is never on the target drawer; it lands on another drawer stack (16), the counter (13), and dishwasher, stove, island, fridge, utensil holder, another cabinet (7); median height 0.79 m (drawer height); cameras left 21, wrist 9, right 6. A visibility-gate change cannot fix this (the gate already admits it; the drawer gate is 0.02). The fix chain's extra cabinet finds were also mostly the wrong cabinet (D43c). Base perception's remaining problem is fixture identity ('the left drawer' among several stacks), which needs the pointer to resolve the referent (or a side/nearest rule as in the map mode), not more geometry.

## Tue Dec 01 10:54 - D43b tuning (seeds 7000-7059, cab, seen2 + tuck + cab_vis 0.02 + snap)
- Side rule margins 0.05 / 0.15 / 0.25 m: all 10/39 all-3, drawer not found 5 each; reference without the side rule (snap only) 10/40, not found 5. The rule runs (it changes the chosen peak, e.g. seed 7004 rank 1 -> 0) but does not change outcomes on the tuning seeds. Frozen 0.15 (no difference; middle value); test on 2000-2394 submitted. Stop rule (research): under 45/246 -> stop base-perception work, report fixture identity as the open problem.

## Tue Dec 01 13:17 - Seed rows for the chain table need the same seam rule
- The D25 waiters (3D seeds 1 and 2 chains at 150k) were submitted Nov 30, before the tuck rule, and inherit no RUA_DRIVE_TUCK. Seed 1 (no tuck): cab 71/250, sink 41/180; seed 2 running. These are no-tuck rows (comparable to D30's no-tuck ablation), not the paper row.
- D45 (own step, Adi's three-seeds rule): tuck rule, oracle base, cab/fix/sink, 3D 150k seeds 0/1/2 on 2000-2394 (35356976-8). Gives the chain table a matched 3-seed 3D row at one checkpoint step; the 240k seed-0 row stays as is.

## Tue Dec 01 13:38 - D43b result: drawer side rule does not help; stop rule applies, base-perception work stops
- **Run.** Cab chain, seen2 base (tuck, cab_vis 0.02, snap) plus the drawer side rule (RUA_SEEN2_DRAWER_SIDE=0.15, frozen on 7000-7059 where all margins tied), 3D 240k, seeds 2000-2394 (35339325). Two shards were OOM-killed (128 GB node, 16 workers): 355 of 395 seeds written, 224 valid.
- **Result.** 29/224 = 13% all-3. Paired with D43c (same settings without the side rule) on the 221 common valid seeds: 28 vs 33 (0 gained / 5 lost, p = 0.06). Drawer not-found 25 vs 33, but no extra find became a chain.
- **Stop rule** (research, binding: under 45/246 -> stop). Even if all 26 missing valid seeds succeeded the total would be 55; on the seeds run, the rule is flat to worse. Base-perception (seen2) work stops here. The paper reports it as the open problem: with a perfect base pose the 3D chains reach 30% (cab), with base pose from the pointer 15%; the gap is fixture identity (which of several drawer stacks or cabinets the sentence means), not geometry.
- **Prediction** (research): not-found 36 -> 15-25 (25 on fewer seeds: at the edge), cab 45-60/246 (missed).

## Tue Dec 01 13:48 - D15 control (seed 0): the point-map image alone hurts; the 3D gain comes from the target
- **Run.** fsc_sentence_pm_all18 (point-map image in place of color, sentence command, no 3D target; same recipe, 150k, seed 0), 18 tasks x 100 episodes (656/1800 = 36%). Paired on the 900 shared episodes (seeds 1000-1049) with sentence 150k seed 0 (RGB + sentence) and 3D 150k seed 0 (point map + 3D target).
- **Result.** Sentence 430/900 = 48%; point map + sentence 334/900 = 37% (94 gained / 190 lost vs sentence); point map + 3D target 614/900 = 68% (322 / 42 vs point map + sentence).
- **Where.** Pick-place collapses without color: CounterToCabinet 22 -> 3, CounterToStove 10 -> 0, DrawerToCounter 12 -> 2, SinkToCounter 22 -> 2, ToasterToCounter 44 -> 9 (of 50); fixture tasks hold or gain (CloseToasterOvenDoor 22 -> 32, OpenStandMixerHead 38 -> 46). The 3D target restores and passes the pick-places (30, 33, 22, 33, 42).
- **Reading.** Depth-like input without color cannot ground an object name; the 3D target supplies the identity. So the 3D policy's gain is the target, not the point-map image (the image alone is -11 points). Seed 1 of this control queued (fsc_sentence_pm_all18_seed1). Zero check: CounterToStove 0/100 is explained by the missing color (object named, not visible as such), not a bug; the 3D policy on the same images scores 33/50.

## Tue Dec 01 14:01 - Primitives track: segmentation rules, pilot design and predictions (written before training)
TABLE THIS FILLS: primitives (new top track, Adi Dec 1, after Xiatao's note; research D46-D48). Owner: experiment agent 1f48977e.
- **Question.** If DEM's skill is smaller than a RoboCasa atomic task (reach, grasp, a constrained move, release, retreat) and the command is a primitive name plus 3D geometry, does it generalize better than the whole-task policy, especially from new start poses and in new kitchens?
- **Data check.** The atomic human demos and the MimicGen demos carry no subtask labels (parquet: task text and name only; MimicGen meta: dataset statistics and task text). RoboCasa's subtask labelers (robocasa/utils/subtask_labeling) cover composite tasks only.
- **Segmentation (policy/primitives.py).** The cuts come from the gripper command (action slot 11) and gripper-to-target MuJoCo contacts, found by replaying each demo's states.npz. The target is the object body for pick-like tasks and the fixture's bodies otherwise. A close counts as a grasp only if it starts at most 30 frames before the first target contact; microwave demos close the fingers early and press with them. Points: reach, grasp and release take the target position (the object body or simlib.truth.target_part: handle, button, knob); a move takes its start and end positions; retreat takes the gripper's end position. Each move's displacement is also stored in the fixture frame, so an oracle goal can be built in a kitchen without a demo. Every primitive carries a 3D target, per research D15: without one the point-map policy cannot tell objects apart.
- **Local check, 10 demos per smoke task:**
  - All 30 segment cleanly. Medians in frames:
    - pick-place: reach 66, grasp 10, carry 88, release 9, retreat 38.
    - drawer: reach 167, grasp 23, pull 64. The demos end holding the handle.
    - microwave: reach, push, retreat.
  - 20 demos checked by eye on left and wrist contact sheets; all 20 cuts are plausible. In one drawer demo the grasp includes about 65 frames of the fingers touching the drawer front before they close.
- **Full trace:** CPU array 35360961 covers 17 arm tasks x 500 demos. NavigateKitchen is skipped because it has no arm contact.
- **Training (pilot, step 1 of D47):** points_3d_dist, the 3 smoke tasks, 20k steps, the same recipe and demos as fsc_points_3d_dist seed 0 (demos 0-449). One change: the command. Each frame's text is "primitive: <name>", the grasp slot holds the segment's target and the place slot its goal (`--primitives-dir`). The action chunk stops at the segment's end, repeat-padded as at an episode's end. Per-task normalization is unchanged.
- **Scoring (policy/prim_eval.py):**
  - (a) Each primitive from held-out demo states (demos 450-499), 2x the demo length.
  - (c) Oracle sequencer: simulator targets, the most common primitive order, 1.5x the 90th-percentile length per primitive. Seeds 1000-1049, on target kitchens and RUA_SCENES=all_new.
  - Zero test (untrained checkpoint, local): reach and the moves score 0. Grasp and release pass from demo states because the fingers already touch the target, so those two rows are reported against that floor.
- **Predictions (Dec 1, before any training):**
  - (a) reach 70-90%, carry 55-75%, pull (drawer opens) 70-90%, push (microwave on) 75-90%.
  - (b) reach from random start poses within 6 cm: 50-75% for primitives vs 30-50% for the whole-task 3D policy. Research predicts 70-90% vs 30-50%.
  - (c) target kitchens: sequenced 40-60% vs whole-task 3D about 50% (seed 1 151/300), within 10 points. All-new kitchens: sequenced 30-45% vs whole-task 31% pooled over 3 seeds (seed 0 35%).
  - Correction, added after research D51: the step-matched control rows already exist. fsc_points_3d_dist is itself a 20k run; seed 0 on the same seeds 1000-1049 scores 83/150 (55%) on target (drawer 42, pick-place 22, microwave 19) and 53/150 (35%) all-new (29/18/6). Those are the (c) comparison rows.
  - If (b) and all-new (c) do not beat the whole-task policy, the smaller skill alone does not buy generalization at this data size.
- **Not run yet:** training, (b) (needs a random-start reset), (d) chains, the D47 six-task pilot with an atomic control, D47b (RGB vs point map, both with the target), D48 (scripted row), D50 (unseen atomic tasks).

## Tue Dec 01 14:25 - Table 1 complete: 3D seed 2 at 150k = 613/900 = 68% (and an analysis-glob correction)
- **Result.** 3D point map + 3D target at 150k: seeds 0/1/2 = 614 / 549 / 613 of 900 (68 / 61 / 68%, mean 65.8%). Sentence at 150k: 430 / 250 / 238 (48 / 28 / 26%, mean 34.0%). Paired per seed, 3D vs sentence: 258/74, 354/55, 401/26 gained/lost. 3D's seed range is 7 points; the sentence's is 22.
- **Correction (my analysis, not the data).** My first read of seed 2 said 547/900 = 61%. The glob `<run>_<step>_*` also matched the watcher's depth-noise sweep folders (`<run>_<step>_noise_clean_<Task>`, `..._noise_d435_<Task>`, 3 smoke tasks), so noisy-depth episodes replaced clean ones for those tasks. With exact `<run>_<step>_<Task>` folders every run has 0 duplicate (task, seed) keys; the other six rows reproduce exactly (614, 549, 430, 250, 238, 334). Rule for scripts: load per task name, never `_*`.
- **Per task.** 3D beats the sentence on 17/18 tasks in the seed mean; SlideDishwasherRack is level for seed 0. NavigateKitchen 35/26/35 vs 1/0/1. The sentence's seed collapse is broad (e.g. ToasterToCounter 44 -> 10 -> 3, TurnOnSinkFaucet 34 -> 5 -> 16); 3D stays within a few episodes per task.
