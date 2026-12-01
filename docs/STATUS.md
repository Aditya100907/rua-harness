# Status

Keep this current. A new session reads it first and continues from "Next".
Last updated: Tue Dec 01 11:15 ET (experiment agent). Older sections below are history.

## Current state (Dec 1)
Read first: docs/DAILY.md (9 am report), docs/paper_tables.md (paper tables), docs/findings.md (one line per result), docs/STANDING_ORDERS.md (incl. the research agent's binding DIRECTIVES in ~/Desktop/APOLLO-Lab/research/litreview-2026-11-27/PROPOSALS.md).
- **Headline (seed 0 pair unless noted):** 3D point-map commands beat sentences on 18 tasks (68 vs 48-51%), in all-new kitchens (51 vs 24%; seed 1 44 vs 10%) and in 3-step chains with an oracle base (30/33/28% vs 13/16/2%). Sentence seeds spread widely (51/31/31% at 300k); a seed-0 retrain on current code reproduces seed 0, so it is seed noise, not code (D39b, final at 150k ~14:00).
- **Chain seam rule (paper):** home, tuck the arm low (home -10 cm x, -25 cm z), drive, home (`RUA_DRIVE_TUCK=-0.10,0,-0.25`).
- **Perception base placement (seen2):** tuned `RUA_SEEN2_CAB_VIS=0.02` + `RUA_SEEN2_SNAP=1`; sink 22%, cab 15%, fix 9%. Last round (drawer side rule, `RUA_SEEN2_DRAWER_SIDE=0.15`) testing; stop rule < 45/246 cab -> report fixture identity as the open problem.

## Running (Dec 1 11:15)
- GPU (8/8): 3D 18-task seeds 1 (to 300k) and 2 (150k ~12:25); 3D + masks 18-task seeds 0 (df session) and 1; 3D with D435 depth noise (18 tasks); sentence seed 0 and 1 retrains on current code (150k ~14:00); MeanFlow full run.
- CPU: D43b drawer side-rule test (cab seen2, 2000-2394).

## Next
1. 3D seed 2 at 150k: fill Table 1 per seed and the 3-seed mean (reporting rule in decisions_log Dec 1).
2. Sentence seed 0/1 retrains at 150k: close D39b; then findings lines with 3-seed comparisons.
3. D43b result: apply the stop rule.
4. Evening: 9 pm DAILY + PR #1 update.

## Blocked / needs Adi
- Whether base-perception tuning (seen2) is wanted at all ("drop base-mapping variants", Nov 30): research agent capped it at this round.
- PR #1 merge (never merged by agents).


## Goal for Sun Nov 29, night
Three conditions on RoboCasa's 18 atomic-seen tasks: policy alone, agent alone, agent plus policy. Success, seconds, LLM calls and tokens per episode.

## Done
- Repo created, first commit `b180b55`. William invited.
- `rua_harness/command.py` and `geometry.py`: command format v0 and geometry helpers. 8 tests pass.
- `docs/agent_port_spec.md`: William's spec.
- DEM, robosuite and RoboCasa installed on Adi's Mac. DEM's tests pass, a 10-step run on fake data works, a random-action RoboCasa episode renders.

- Bouchet login works (Nov 26, through the web portal with the Yale VPN on). User `ak3288`, group `pi_dr877`. Home `/nfs/roberts/home/ak3288` (125 GiB, 500,000 files). Project `/nfs/roberts/project/pi_dr877/ak3288` (group 4 TiB, backed up). Scratch `/nfs/roberts/scratch/pi_dr877/ak3288` (group 10 TiB, purged after 30 days). Plan: code and environment in project, datasets and simulator assets in scratch, checkpoints worth keeping in project.

- SSH from the Mac works: `ssh bouchet` (config in `~/.ssh/config`, one Duo approval lasts 8 hours through a shared connection).
- Test GPU job on `gpu_devel` started with no queue wait (Nov 26, 9:24 pm, holiday evening) and got an RTX 5000 Ada with 32 GB. The cluster has `miniconda/26.9.4` as a module and `git`. No `conda` on the path until `module load miniconda`.
- Bouchet environment built with `setup/setup_bouchet.sh env` (Nov 26, about 9:55 pm): numpy 2.2.5, torch 2.15.0 with CUDA, MuJoCo 3.3.1, DEM tests pass. Hugging Face login done on the cluster.
- Kitchen assets and the 18-task demo download started on Bouchet at about 10:05 pm (one copy each). **Not yet verified:** that both finished, that each task has 500 episodes, and `setup_bouchet.sh simtest`.

- Nov 26, setup and first runs (branch `command-format-study`): downloads verified (18 tasks, 500 to 543 episodes, `docs/dataset_notes.md`). Kitchen assets were incomplete on Bouchet (login-node download killed); re-downloaded by job 34840169. `SIMTEST OK` (job 34841443, gpu_devel, EGL works; 35.6 s for env creation plus 20 steps).
- Replay test (`policy/replay_test.py`) on the Mac: OpenDrawer 10/10, TurnOnMicrowave 10/10.
- Data loader `policy/data.py` and frame store `policy/extract_frames.py`; `tests/test_data.py` passes (6 tests). Frames for all 18 tasks extracted to `$SCR/frames` (job 34840595).
- Training script `policy/train.py`: 50 steps on the Mac (MPS) with falling loss (4.79 to 0.79), stop and resume continues the step count.
- Eval wiring test (`policy/eval.py --wiring`) on the Mac: OpenDrawer 3/3, env state matches the recording to 1e-8, rendered image matches the video within 2 grey levels.
- Nov 27, first runs: replay 10/10 on all 3 smoke tasks on Bouchet; wiring 30/30 and zero test 0/28 on Bouchet; speed test 3.27 steps/s on H100 (batch 64). Hindsight labels for all 18 tasks (`docs/labels_notes.md`). Five command formats (`policy/variants.py`), eval with ground-truth commands and error modes (`policy/commands_gt.py`), held-out object split (`policy/heldout.py`), `run_skill`, the commander (`policy/commander/`), simlib, depth re-render, paper scaffolding. Full list: `docs/MORNING_REPORT.md`.

- Nov 27 (Part S): LIBERO set up on Bouchet as a second benchmark, in its own env `envs/libero` (robosuite 1.4.1, MuJoCo 2.3.7, plus DEM). Demos for libero_spatial and libero_object on scratch. Random episode, replay test, eval wiring and a CPU training smoke test pass. No LIBERO training launched. Details, numbers and the launch command: `docs/libero.md`.

- Nov 28: `robot.run_skill` built inside HexaShell's RoboCasa port (`setup/patches/hexashell_run_skill.patch`, on top of the target split; policy service `policy/hexashell_tool/service.py` in our env; loop through `CasaSim.step` in `casa.py`). Scripted test on Bouchet (no LLM, jobs 34973677, 34975907): OpenDrawer seeds 1000-1009, HexaShell + run_skill 9/10 = policy/eval.py 9/10, same outcome and step count on every seed after a float32 fix. How to run conditions (b) and (c), and open questions for William: `docs/system_benchmark.md`.

- Nov 29: LIBERO points_2d built (labels for all 1,000 spatial and object demos from the BDDL goal, marks checked by eye), zero tests 0/15 (sentence) and 0/6 (points_2d, eval marks checked by eye); libero_sentence and libero_points_2d (both suites, 60k, mse) queued in pool B; the watcher scores libero_* runs on CPU (docs/libero.md).
- Nov 29: point-map depth-noise sweep done (docs/sim_to_real.md section 3). The d435-trained point-map runs' 0% was clean-depth scoring, not an eval bug (research_journal Nov 29 05:00); eval now uses a checkpoint's training noise by default. Mixed-noise run fsc_points_3d_dist_dn_mix queued (pool B).

- Nov 29: Xiatao's Drive weights downloaded ($SCR/xiatao_weights), converted and scored (docs/xiatao_weights.md). They are 8-task MeanFlow heads (mmBERT-small, pi0.5-distilled vision), not the 18-task paper policy; no norm files (rebuilt). His protocol reproduces his 62.5% (ours 62.8% on his 8 tasks); 25.7% over all 18 (0 on the 10 untrained tasks); our 18-task regression model 65.4% on the same 8.

## Key finding (Nov 27)
Stock DEM trained with the MeanFlow recipe does not learn usable actions here: run1 (3 tasks, 20k) 0% on drawer and pick-place; run2 (18 tasks) 0% at 70k; on training frames its actions are worse than the mean action and dominated by sampling noise. Plain regression through the same pipeline memorizes one demo (normalized MSE 0.0019) and learns on 3 tasks, so the data, vision and head pipeline is sound; MeanFlow's optimization is the suspect. Shipped and recomputed quantiles are identical (`docs/quantile_comparison.txt`). Details: `docs/research_journal.md`, `docs/experiment_log.md`.

## Never run
- A policy that scores above 20% on any smoke task (the gate).
- The container build and the GitHub workflow.

## Results so far (Sat Nov 28, 13:34)
- 18-task stock DEM with regression: 51.2% at 300k steps (paper 55.6% with MeanFlow).
- Format study (3 tasks, 3 seeds for sentence, kv_text, points_2d): points_2d beats sentence on drawer (65 vs 53%) and microwave (56 vs 44%); kv_text no different; learned 3D point tokens worse (1 seed). Policies follow the name, not the point (distractor test). Full tables: `docs/MORNING_REPORT.md`, `docs/research_journal.md`.

## Running (Sat Nov 28, 13:34; watcher queue)
- Pool S, the scavenge partition (Nov 29): preemptible training on top of the 8 regular GPUs, its own cap
  (`SCAVENGE_CAP`, 8). Add `S | RUN | train.py args` lines to `runs/queue.txt`; preempted runs save on SIGTERM,
  requeue and resume. Limits and how-to: docs/cluster_notes.md.
- Qwen3.8-Flash-Next server smoke test (job 34975270, 2 x H200, 1 h): weights (186 GB) and env `envs/vllm030` (vLLM 0.33.0) ready. Waits for 2 GPUs under the 8-GPU cap: starts when the first of 5 training runs ends (about 21:40) unless one is stopped earlier. Then one tool-call request, one structured request, one decode test and ONE OpenDrawer episode. docs/vlm_commander.md.
- Name dropout 0.5 for points_2d and points_3d_rgb (can points carry the object choice?); Part N sweeps follow automatically.
- Held-out objects: sentence and points_2d on the object split, scored on held-out val scenes.
- points_2d and kv_text on all 18 tasks (300k).
- Second seeds for points_3d and points_3d_rgb.
- Diffusion Policy baseline (docs/diffusion_policy.md): dp_smoke x 3 seeds (20k) and dp_all18 (300k) queued in pool B, Sat Nov 28 15:40.
- SAM 3 service: stopped; start on demand with HexaShell runs (`docs/sam3_service.md`).

## Next: policy track (new priorities from Adi, Nov 27 afternoon)
- **(Nov 28 16:55)** Split v2 built and in use (docs/heldout_split.md): 12 held-out categories, 13.6% of demos out of training, pick-place val 35 / test 36. gen_v2_* runs (points_2d nd30 x3, nd0, sentence) queued first in Track B.
- **(Nov 28 16:00, Adi's answers)** Split v2 (one held-out set over all tasks' scenes, near-twins out, familiar-object-in-target-spot test scenes out) is being built; gen_* runs held until it exists; v1 objsplit results are rough. Gate 1 = twin conflicts (tw_* runs, twin-point eval); cross-class conflicts (distractor sweeps) reported separately. Next after that: a pointing model trained on simulator ground truth (training kitchens and objects only, images only at test time) to raise agent pointing accuracy.
- **(Nov 28 15:40, Adi's standing direction)** Track B top: generalization test on held-out objects by point (gen_* runs queued; scored at 0/1/3/5 cm and name dropped). Frontier gate in docs/findings.md. Larger open VLMs (Qwen3-VL-30B-A3B, 32B) downloading for weak-to-strong agents. Track A: run_skill in HexaShell (helper), Diffusion Policy (helper), composite chaining test, 18-task points_2d and kv_text.
1. **Gate: PASSED** (abl_mse 22/50 on OpenDrawer).
2. **Format study: LAUNCHED on mse** (16:54). Queue written by `bash policy/slurm/format_study_queue.sh <obj>` writes the queue (sentence, kv_text, points_2d, points_3d_rgb, points_3d, pose_path; 3 smoke tasks, 20k steps, same seed and data, left + wrist, shipped quantiles; then 18-task sentence). Then restart the watcher with only these runs queued. One GPU per run.
3. **Batch-size test** (mf_ddp4_bs256): report whether raw_mse and the conditioning check beat the mean action.
4. **Xiatao's weights:** when they arrive, `python -m policy.research_ckpt --head ... --vision ... --norm ... [--norm-stats ...] --lang neobert|mmbert --out DIR`, then `bash policy/slurm/score_research.sh DIR/ckpt_0000000.pt`; fine-tune any format with `policy.train --init-from DIR/ckpt_0000000.pt`. Tested on random-init stand-ins.
5. Push after every commit.

## Next: agent track (William)
See `docs/agent_port_spec.md`.

## Blocked
- Watcher restart to load block 2e (varied-start scoring) was refused by the permission system for a helper (Nov 29 ~21:00); not done on its behalf. Workaround in followups item 24 (multistep_when_ready.sbatch by hand). Adi can restart: scancel -n watcher; sbatch policy/slurm/watcher.sbatch.
- (Nov 29 06:55) Yale's hosted LLM endpoint (module ycrc-llm, Qwen3.8-Flash-Next) returns "upstream unavailable" since about 03:45. Blocks agent-plus-policy HexaShell episodes (gateway errors are set aside, the job skips finished seeds) and the Flash-Next composite run (probe job 35036077 starts it when the endpoint answers). William's baseline uses the same endpoint. Fallback for our own experiments: self-hosted Flash-Next (vlm_server_flash.sbatch, fusion pass off, not yet confirmed to start) or Qwen3-VL-8B/32B.
- (Nov 28 17:05) Failure analysis of William's 7 OpenDrawer episodes: his records in /home/wpg7/HexaShell/results/baseline/ are not readable from Adi's account. Needs William to copy them to $PROJ/apollo-lab/runs/hexashell_baseline/ or open group read (asked in docs/for_william.md).
- Backlog 9 (session on Bouchet's agent partition): built and dry-run tested; needs Adi's Claude login on Bouchet and a GitHub push credential (`docs/decisions_needed.md` item 6, `setup/agent_session_README.md`).
- Nov 27, 07:10: SSH to Bouchet needs a new Duo approval (the 8-hour shared connection expired). Asked Adi to run `ssh bouchet` once. Until then: no syncs, the fixed watcher is not restarted (it was stopped at 06:30 after its resubmit bug); jobs already queued keep running.
- Part W (RPent baseline): needs a planner LLM with credentials, which costs money or needs a terms check (Adi: `docs/decisions_needed.md` item 5). RPent is installed and its simulator checks pass (`docs/rpent_notes.md`).
- HexaShell already has a RoboCasa port; whether William still ports it is Adi's call (`docs/decisions_needed.md` item 1).
- (Resolved Nov 26) No lab API key or budget. No private DEM data loader or evaluation script. See Decisions.
- Bouchet limits found tonight: gpu_devel allows 1 job submitted at a time and 12 CPUs; gpu_h200 allows at most 6 CPUs per GPU.

## Decisions
- Nov 26: all 18 tasks, not 3. The 3 are the smoke test.
- Nov 26: the agent is HexaShell's real tools ported through its `EpisodeAPI`, with its own perception.
- Nov 26: stock DEM for the baseline. New inputs come with the format study.
- Nov 26: the real robot waits until the format study is done.

- Nov 26: no lab LLM budget. The agent runs through a coding-agent CLI on a personal subscription. Log tokens per episode anyway and report cost at API list prices. Size the episode count to the subscription's limits after the smoke test.
- Nov 26: no private DEM code exists. The data loader and evaluation script are built here from scratch.

## After the weekend
- Dataset for the format study: replay demos with depth, build point maps, label each demo's command in every format.
- Read X-Harness and GR00T 2 in full before fixing the list of formats.
