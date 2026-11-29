# LIBERO as a second benchmark (Part S)

LIBERO (https://github.com/Lifelong-Robot-Learning/LIBERO) is a tabletop benchmark: a Panda arm, an OSC_POSE controller at 20 Hz, 130 language-conditioned tasks in suites. We use `libero_spatial` and `libero_object` first (10 tasks each, 50 human demos per task, 50 fixed init states per task for evaluation).

## Where things are on Bouchet
| What | Path |
|---|---|
| LIBERO code | `$PROJ/apollo-lab/LIBERO` (commit `8f1084e`, 2025-03-15) |
| Conda env | `$PROJ/envs/libero` (Python 3.11; separate from `envs/dem`; `pip freeze` in `envs/libero/pip_freeze.txt`) |
| LIBERO config | `$PROJ/libero_config/config.yaml` (`LIBERO_CONFIG_PATH`; without it LIBERO asks a question on first import) |
| Demos | `$SCR/datasets/libero/<suite>/<task_name>_demo.hdf5` (Hugging Face mirror `yifengzhu-hf/LIBERO-datasets`) |
| Job scripts | `policy/slurm/libero_{common.sh,setup,download,replay,train,eval}.sbatch` |
| Code | `policy/libero/` (`sim.py`, `data.py`, `replay_test.py`, `eval.py`, `train.py`, `random_episode.py`) |

`envs/libero` pins: robosuite 1.4.1 (LIBERO needs the 1.4 API; RoboCasa's robosuite 1.5 fork would break it), MuJoCo 2.3.7, numpy 1.26.4, bddl 1.0.1, gym 0.25.2. It also has torch 2.15.0 and DEM (editable) so evaluation runs the policy and the simulator in one process. LIBERO's own `requirements.txt` (torch-era transformers 4.21, robomimic, wandb, numpy 1.22) is not installed: those are only for LIBERO's lifelong-learning baselines. `envs/dem` was not touched.

## State and action layout, and how they map to DEM
DEM has no fixed layout; `DEMConfig(action_dim, proprio_dim)` is set per benchmark. RoboCasa uses 12 / 16. LIBERO uses 7 / 8.

**Action (7)**, passed to the env as is: `0:3` delta end-effector position, `3:6` delta end-effector rotation (axis-angle), both in [-1, 1] and scaled by the OSC controller; `6` gripper, -1 open, +1 close. No reordering (RoboCasa needs one). At evaluation the gripper is snapped to -1 / +1 by sign and the action clipped to [-1, 1].

**State (8)**, the layout openpi and OpenVLA-OFT use: `0:3` eef position (world frame), `3:6` eef orientation as axis-angle, `6:8` the two finger joint positions.
- From demos: `obs/ee_states` (6) and `obs/gripper_states` (2).
- From the live env: `robot0_eef_pos`, `quat2axisangle(robot0_eef_quat)`, `robot0_gripper_qpos`.
- The replay test checks that the two agree at t = 0 (column `state8_err0`).
- Not used: `obs/joint_states` (7 arm joints), `robot_states`.

**Cameras (2)**: `agentview` (scene) and `robot0_eye_in_hand` (wrist), the pair the DEM README describes. Demos store them at 128 x 128 upside down (OpenGL origin). `policy/libero/sim.py:upright` flips the rows (as `policy/sim.py:images` does for RoboCasa) and resizes to 256 bilinear. The same function serves the data loader and the live env, and the env renders at 128 like the demos, so training and evaluation see the same pixels. Note: OpenVLA rotates LIBERO images 180 degrees (flips both axes). Our choice (rows only) is the physically upright image; it only has to match between training and evaluation, which it does by construction.

**Normalization**: as RoboCasa (`policy/data.py`): per-task q01..q99 to [-1, 1], then a z-score over all tasks on the policy's normalizers. Task keys are `<suite>/<task_name>`.

**Language**: the task's `language_instruction` from the hdf5 `problem_info` (same string as `benchmark.get_task(i).language`). One instruction per task.

## Evaluation protocol (`policy/libero/eval.py`)
Standard LIBERO: per task, episode i starts from benchmark init state i (50 per task); 10 no-op steps so objects settle; predict 16 actions, execute 8; stop on `env.check_success()` or the suite step limit (spatial 220, object 280, goal 300, libero_10 520). One CSV row per episode, results/README.md columns plus `suite`, `model_seconds`. `--wiring` plays demo i's actions through the same loop with rendering, no policy.

## What was run and the numbers (Nov 27, 2026)
| Step | Job | Result |
|---|---|---|
| Env build (`libero_setup.sbatch`, day CPU) | 34847921 | env built and imports pass (numpy 1.26.4, MuJoCo 2.3.7, robosuite 1.4.1, torch 2.15.0+cu132, DEM). The final random-episode step failed (`libero` not importable, see "Fixes" below) |
| Download (`libero_download.sbatch`, day CPU) | 34848501 | libero_spatial 10 files, 5.9 GB; libero_object 10 files, 7.0 GB; about 25 s in total. 50 demos per task, 1,000 demos, 136,757 frames |
| Random-action episode, headless EGL on a CPU node (llvmpipe) | 34848528 (srun) | `RANDOM EPISODE OK`: env built and reset in 29.5 s, 50 random steps in 21 s with two 128 px cameras (about 0.4 s per step on 2 CPUs). Saved frames look upright: `runs/libero/random_episode.png` |
| Replay test, first 10 demos of tasks 0 to 2 per suite, no scene XML | 34848692 | spatial 10, 9, 9; object 9, 9, 7 (of 10) |
| Same, salad dressing task, with the demo's scene XML | 34849157 (srun) | 10/10 (was 7/10) |
| **Replay test, all 50 demos of all 20 tasks, with scene XML** | 34849177 (spatial), 34849178 (object) | see table below |
| Eval wiring: demo actions through `policy/libero/eval.py` with rendering | 34849041, 34849179 | spatial task 0: 3/3; object tasks 0 and 2: 5/5 each. Videos in `runs/libero/wiring_34849179/` |
| Data loader on real demos | login node | one task: 5,068 samples, images [2, 256, 256, 3] uint8, state [8], actions [16, 7]; loader frame matches the env frame orientation (`runs/libero/loader_sample.png`) |
| Training smoke test, `envs/dem`, CPU, `--offline` (random towers), 3 steps, both suites | 34849479 | `TRAIN DONE`, checkpoint has `action_dim 7`, `proprio_dim 8`; 1,000 episodes, 136,757 samples, 20 instructions |

Replay test with the scene XML. "first 10" is the requested test (at least 9 of 10 demos per task):

| Suite | Task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spatial | first 10 | 10 | 10 | 10 | 10 | 10 | **6** | 10 | 10 | 9 | 10 | |
| spatial | all 50 | 48 | 48 | 50 | 49 | 49 | 41 | 49 | 43 | 45 | 43 | 465/500 (93.0%) |
| object | first 10 | 9 | 10 | 10 | 10 | 9 | 9 | 9 | 10 | 10 | 10 | |
| object | all 50 | 47 | 48 | 49 | 47 | 44 | 45 | 48 | 48 | 50 | 48 | 474/500 (94.8%) |

**Result: 19 of 20 tasks pass the 9-of-10 test. libero_spatial task 5 ("pick up the black bowl on the ramekin and place it on the plate") fails: 6/10 with the scene XML, 7/10 without (job 34853733), 41/50 over all demos.** Holding still 30 steps after the last action adds only one success (object task 9). The bowl starts perched on the ramekin, so small contact differences likely change the outcome. Open-loop action replay of raw LIBERO demos is known not to be exact (OpenVLA re-recorded LIBERO and dropped demos that failed replay). This does not block training: the loader trains on the recorded observations, not on replays. Per-demo rows: `runs/libero/replay_34849177.csv`, `replay_34849178.csv` (also copied to `~/apollo-lab/runs/libero/` on the Mac). If a clean subset is wanted, these CSVs list the 61 demos that fail replay.

Other measured facts:
- State check at t = 0: the env's 8-number state after loading `states[0]` differs from the recorded `ee_states + gripper_states[0]` by a median of 0.005 (max 0.026). LIBERO's `scripts/create_dataset.py` records observations after each `env.step(action)` while `states` are before it, so the recorded obs may lead the stored state by one step. The measurement after one step (`state8_err_after1`) is about the same size, so this is not settled. Not checked: whether shifting actions by one step helps a trained policy.
- `max_state_err` (MuJoCo state drift from the recording) is large (0.2 to 10) even in successful replays, so the flattened states do not match exactly. Success is what counts.

### Fixes needed along the way (all in the repo)
- `pip install -e LIBERO` does not make `libero` importable (the top folder has no `__init__.py`); a `.pth` file adds the clone to the path.
- `benchmark.get_task_init_states` fails on torch 2.6 and later (`weights_only` default); `sim.init_states` loads the same file with `weights_only=False` (file from the LIBERO clone).
- The demo scene XML points at the LIBERO authors' machine (`/Users/yifengz/.../chiliocosm/assets/`); `sim.reset_to_demo` rewrites those paths to the clone's assets.
- `imageio-ffmpeg` was missing for wiring videos; installed.

### Not verified
- Any trained or untrained DEM checkpoint on LIBERO (no GPU job was launched). The eval runner's `act` was run only on the Mac with an offline checkpoint, which stops at tokenization as expected (no tokenizer offline); a real checkpoint uses the same code path as RoboCasa's `PolicyRunner`.
- Evaluation speed on a GPU node (rendering is EGL; on a GPU node it should use the GPU, not llvmpipe).
- libero_goal and libero_10 (not downloaded).

## Launch command for a stock-DEM LIBERO run (NOT launched)
Training runs in `envs/dem` (it needs only h5py and opencv, both there, plus the cached DINOv3 / NeoBERT weights), through `policy/libero/train.py`, which calls `policy.train.main` unchanged with the LIBERO dataset and `DEMConfig(action_dim=7, proprio_dim=8)`. Same recipe, checkpoints, resume and self-resubmission as RoboCasa runs.

```bash
# on a login node, after: squeue -u ak3288   (check the GPU cap and that no libero_train job exists)
cd /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness
RUN=libero_spatial_dem ARGS="--suites libero_spatial --steps 30000 --batch 64" \
  sbatch --job-name=libero_spatial_dem --partition=gpu --constraint="gpu:l40s|gpu:a40" --time=08:00:00 \
  policy/slurm/libero_train.sbatch
# then evaluate (in envs/libero, GPU):
CKPT=/nfs/roberts/project/pi_dr877/ak3288/checkpoints/libero_spatial_dem/ckpt_0030000.pt SUITE=libero_spatial \
  sbatch policy/slurm/libero_eval.sbatch
```
Zero test first (rule: tests before trust): train with `--steps 0` is not supported, so build an untrained checkpoint by running the same command with `--steps 1 --lr-head 0 --lr-vision 0` into a separate RUN and evaluate it with `EPISODES=5`; expect about 0%.

The step count is a starting guess, not tuned: 30k steps at batch 64 is about 1.9M samples. libero_spatial plus libero_object have 1,000 demos and 136,757 frames together (from the training smoke test), and libero_spatial alone has about 50k (task 0 has 5,068 frames), so 30k steps is about 38 epochs of it.

## points_2d on LIBERO (Nov 29, 2026)
Standing orders backlog item 6: LIBERO with the sentence format and the best point format (points_2d).

**Command.** `policy/libero/points.py`. The grasp object and place target come from the task's BDDL goal (`(On akita_black_bowl_1 plate_1)`, `(In alphabet_soup_1 basket_1_contain_region)`; a region is replaced by its parent object). Text is RoboCasa's kv_text style, `skill pick place object akita black bowl to plate`. Marks: grasp green, place red, radius 4, drawn on the agentview image at 256 px (the fsc_points_2d drawing); the wrist image gets none. Points are the bodies' world positions in the start state, projected with the agentview camera (fixed in the world, so marks stay put during an episode).

**Why LIBERO is a good test for points.** Every libero_spatial scene has two identical black bowls. The kv_text names only "akita black bowl", so the name is ambiguous; the sentence format disambiguates with spatial words ("the one next to the cookie box"), points_2d only with the mark.

**Labels.** `python -m policy.libero.label_points` (job `policy/slurm/libero_label.sbatch`, envs/libero, CPU) loads each demo's scene XML and first state and writes `$SCR/labels_libero/<suite>.json` plus a check image per task (the demo's own recorded agentview frame 0 with the marks). Test run with 3 demos per task (job 35035182): in the 4 check images I viewed (spatial tasks 0, 4, 7; object task 0) the marks sit on the commanded bowl or can and on the plate or basket; the grasp pixel varies by 0 to 5 px across demos of one task.

**Training.** `policy.libero.train --format points_2d --libero-labels DIR` (LiberoDataset builds the text and marks; plain DEM). The watcher launches `libero_*` queue lines through `libero_train.sbatch` (launch_train.sh) and scores their checkpoints with `policy/slurm/libero_eval_array.sbatch` (CPU, one array element per task, every 20k steps with 20 episodes and the final one with 50).

**Evaluation.** `policy.libero.eval` builds the perfect command live after the 10 settle steps from simulator truth (grading-style ground truth as stand-in for a perfect agent, as in RoboCasa's perfect-command rows) and saves the first marked frame per task (`task<id>_marks.png`). With objective mse it samples with z0 = 0, as RoboCasa's PolicyRunner does.

**Tests and queue (Nov 29).** Zero test: an untrained sentence checkpoint (`untrained_libero_sentence`, 1 step at learning rate 0, CPU) scores 0/15 on libero_spatial tasks 0 to 2 (5 episodes each, CPU, about 55 s per 220-step episode). The points_2d training path runs (1 CPU step, `untrained_libero_points_2d`). Labels: `$SCR/labels_libero/{libero_spatial,libero_object}.json`, 50 demos per task, grasp pixel spread 0 to 6 px within a task. Queued in pool B: `libero_sentence` then `libero_points_2d` (both suites in one model, 60k steps, batch 64, objective mse, seed 0). Not run yet: any trained LIBERO checkpoint.

## Results: sentence vs points_2d (collected Sun Nov 29, 12:10)
Both suites in one model per format, 60k steps planned, batch 64, objective mse, seed 0. Scored by the watcher on CPU nodes: 20 episodes per task at 20k and 40k, 50 (the benchmark's 50 init states) at the final checkpoint. Perfect commands (simulator truth) for points_2d. Wilson 95% intervals.

| Run | Step | libero_spatial | libero_object |
|---|---|---|---|
| untrained (zero test) | 1 | 0/15 sentence, 0/6 points_2d | not run |
| libero_sentence | 20k | 154/200 = 77.0 [70.7, 82.3] | 175/200 = 87.5 [82.2, 91.4] |
| libero_sentence | 40k | 174/200 = 87.0 [81.6, 91.0] | 186/200 = 93.0 [88.6, 95.8] |
| **libero_sentence** | **60k (final)** | **437/500 = 87.4 [84.2, 90.0]** | **463/500 = 92.6 [90.0, 94.6]** |
| libero_points_2d | 20k | 185/200 = 92.5 [88.0, 95.4] | 187/200 = 93.5 [89.2, 96.2] |
| libero_points_2d | 40k, 60k | training (31k at 12:05), scored automatically | |

- At equal steps (20k), points_2d beats the sentence by 15.5 points on libero_spatial and 6 on libero_object. On spatial the gap sits in 3 tasks (20 episodes each, sentence vs points_2d): task 5 "black bowl on the ramekin" 7 vs 16, task 8 "black bowl next to the plate" 13 vs 18, task 9 "black bowl on the wooden cabinet" 7 vs 17. Every spatial scene has two identical bowls, and the sentence must pick one by a spatial phrase; the mark points at it. At 60k the sentence still trails on exactly those three (42, 33, 38 of 50; the other seven tasks 41 to 49).
- points_2d at 20k is already at or above the sentence's 60k score on both suites. One seed each; a second seed is not queued.
- Task 5 is also the task whose own demos replay worst (41/50, replay table above), so part of its gap may be contact noise, not command ambiguity.

### Published LIBERO numbers (verified rows in docs/related_notes.md only)
docs/related_notes.md has no verified number on the standard libero_spatial or libero_object suites for a DEM-like policy (small policy, trained from demos, language-conditioned). So no head-to-head row is claimed. What it does verify, all on other LIBERO variants:
- GR00T 2 (App. G.2): on 45 LIBERO-PRO tasks, 448 episodes, a point-and-path-conditioned checkpoint goes from 69.6% (language-only checkpoint) to 85.0% with markers drawn, and 72.5% with nothing drawn. Same direction as ours (points over language with matched retraining), on a harder variant.
- Direct Action-Head Injection 2606.27663 (LIBERO-PRO task perturbation): base 31.2, visual marker 40.3, text 42.5, 2D AdaLN 47.7, 3D AdaLN 77.5.
- LangForce 2601.15197: LIBERO-Goal 97.4 (vs 9.8 vision only). Different suite (goal), not compared.
- "Detecting Is Not Choosing" 2611.29553: on LIBERO-Spatial, 3.18 mm of point error removes 70% of the point gain. Relevant to the next test (point-error sweep on LIBERO).
Commonly quoted standard-suite numbers (OpenVLA, Diffusion Policy, pi0 on libero_spatial / libero_object) are not in related_notes and are not cited here until checked against the papers.
