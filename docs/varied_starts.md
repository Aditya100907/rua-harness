# Varied start states for the policy (design note, Nov 29)

Adi's standing order (Nov 29 20:30, "Multi-step first", task 2): train a policy on varied start states, from composite
demo segments plus MimicGen data if RoboCasa has it for our tasks. Homing (reset) is a fallback, not the solution.

## The problem in numbers
- Chain ladders, fs_mse_sentence_all18 300k, no homing: step 2 after a passed step 1 is 1/64 = 1.6% [0.3, 8.3],
  against 49/108 = 45.4% alone (journal Nov 29 17:30). At step 2 the hand is 40 to 61 cm from its start pose.
- Hand-off from the HexaShell agent's poses: 156/450 = 34.7% against 271/425 = 63.8% from the demo start (18 tasks;
  journal Nov 29 15:00, 16:00).
- Homing between steps brings step 2 back to 16/61 = 26.2% (journal Nov 29 18:50). That is the fallback.

## What RoboCasa v1.0.1 (425684d) has
- **MimicGen data exists, pretrain split only.** `ATOMIC_TASK_DATASETS[task]["pretrain"]["mg_path"]` in
  robocasa/utils/dataset_registry.py, source name `mg` (download script: `--split pretrain --source mimicgen`).
  17 of our 18 atomic tasks have one; NavigateKitchen does not. No composite task has one, and the target split has
  none (human only). The registry also lists `mg_5x5_path` and `mg_5x1_path` for each of these 17 tasks, but they have no
  Box link in box_links_ds.json, so they cannot be downloaded.
- Size: 10000 demos per task by the registry (OpenCabinet 5000; CloseBlenderLid's folder holds 10139). Box tars
  2.9 to 11.4 GB, 106.9 GB for the 17 tasks (measured with range requests, Nov 29). LeRobot v2.0, the same 16-number
  state, 12-number action and 3 cameras as the human data; no `extras/` (no saved simulator states, so no replay
  or mid-task restore from MimicGen demos). Kitchens are the pretrain split's, not the target split's.
- **MimicGen does not vary the arm's start.** First-frame gripper pose, distance from the pooled demo home pose
  (`scripts/start_spread.py`, CloseToasterOvenDoor, first 300 MimicGen demos vs the 505 target human demos):
  median 1.3 cm, p90 2.3 cm, 2.6 deg in both. MimicGen varies object and fixture poses and re-times the motion
  between subtasks, but every demo starts from the env's reset pose. Full 17-task table: runs/start_spread_mg.json
  on Bouchet (job mg_enqueue).
- **Composite segments do.** DeliverStraw subtask segments (episodes 20 onward, as training uses them): segment
  starts median 41.4 cm and 29.5 deg from home, p90 65.4 cm; 50% start over 40 cm away. That is the range of the
  ladder seam (40 to 61 cm).
- **Trimming the first frames of atomic demos adds nothing.** DEM has no history input and training already samples
  every frame of every demo as an input with the full-task sentence, so a trimmed demo's first frame is already a
  training sample. (In OpenDrawer, 81% of all demo frames have the hand over 40 cm from home.) What the seam start
  has that training lacks is the combination: a hand far from home, the task not yet begun in the scene, and the
  new task's sentence. Composite segments are the only data with that combination.

## Training set and runs (one change at a time)
| run | atomic 18 | composite segments (16 composites, ep 20+, segment stats, 50% of draws) | MimicGen (17 tasks, first 500 each) | status |
|---|---|---|---|---|
| fs_mse_sentence_all18 300k | yes | no | no | baseline (ladder, hand-off, 18-task numbers exist) |
| compft_sentence_all18_60k_segstats | yes | yes | no | running (job 35118016, pool A; 10k of 60k at 20:30) |
| vs_mg_sentence_all18_60k | yes | yes | yes | queued as pool S line by job mg_enqueue after download and frames |

Both fine-tune 60k steps from fs_mse_sentence_all18 300k (lr 1e-4 head, 5e-5 vision, warmup 1000, batch 64, cams
left wrist, mse). compft vs 300k tests composite segments (part a). vs_mg vs compft tests MimicGen (part b) and
nothing else. MimicGen demos use the source task's stage-1 statistics from the init checkpoint (as self-collected
data does); 17 x 500 demos are about half of the atomic frames, so about a quarter of all draws.

Code: `<Task>__mg` virtual tasks (policy/paths.py, first `--mg-episodes` demos, policy/data.py), `--mg-tasks` in
policy/train.py, frames with policy/slurm/mg_extract.sbatch (left, wrist), download policy/slurm/mg_download.sbatch.

**Eval scenes stay out.** Atomic evaluation is on the target split's kitchens and seeds; MimicGen demos come from
the pretrain split's kitchens. Composite demos 0-19 (the composite evaluation scenes) give no segments. The ladder
seeds (2000-2094) are generated scenes, not demos. Caveat: a policy trained on MimicGen has seen pretrain kitchens,
so it must not be scored on the "unseen kitchens" presets that use pretrain kitchens (all_new, heldout_pre).

## Scoring (no homing anywhere)
`policy/slurm/multistep_score.sh <ckpt> <note>` (watcher block 2e for compft_* and vs_* final checkpoints, after a
watcher restart; until then `policy/slurm/multistep_when_ready.sbatch` waits for compft's 60k checkpoint):
1. Chain ladders gated, no reset, cab, sink and fix, seeds 2000-2094 (as results/parts/ladder_sentence_all18_300k),
   plus step 2 alone. **Key number: step 2 after a passed step 1**, against 1/64 for the 300k checkpoint and 16/61
   with homing. Report the paired step-2-alone rate of the same checkpoint on the same scenes.
2. Hand-off on 18 tasks, last 25 demos, conditions start and agent (HexaShell poses), against 271/425 and 156/450.
3. 5 gate composites (StackBowlsCabinet, KettleBoiling, WashLettuce, DeliverStraw, PrepareCoffee), demo and
   horizon budgets (watcher block 2d for compft_*, 2e for vs_*).
4. 18 atomic tasks, 100 episodes each (watcher step 2), to check nothing regressed against 921/1800.

## Next if segments are not enough
Self-collected seam data: run step 1, then step 2 from the seam with homing plus the policy, keep the step-2
successes, and train on them under the step-2 sentence including the homing motion (policy/self_collect.py). That
teaches the policy to bring itself back instead of relying on a scripted reset. Not built.
