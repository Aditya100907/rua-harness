# HexaShell agent-alone baseline

William's Bouchet checkout. Agents should read this before editing that tree or resubmitting jobs.

Last updated: Sat Nov 28, 2026, 4:45 PM ET.

## Where the code runs

- Checkout: `/home/wpg7/HexaShell` on Bouchet, HexaShell commit `0a2099b` (not dirty at job start).
- RoboCasa: `third_party/robocasa` at `b4684e6`, split `pretrain`. The comparison pin `425684d` is not what this baseline runs.
- Model: `Qwen3.8-Flash-Next` through `module load ycrc-llm`. `HEXASHELL_API_BASE` is set from `OPENAI_BASE_URL`. `HEXASHELL_RUN_SKILL` is unset.
- SAM 3: same GPU as the episode, port 18300, checkpoint `/home/wpg7/HexaShell/checkpoints/sam3.pt`.
- Job script in this repo: `agent/hexashell/slurm/baseline.sh`. On Bouchet it is `/home/wpg7/HexaShell/slurm/baseline.sh`. It skips a seed that already has `results/baseline/<task>_s<seed>-*/result.json`.
- CSV writer: `agent/hexashell/scripts/records_to_csv.py`. The CSV is written only after all 30 episodes, to `results/2026-11-27_agent_only_pretrain_n10.csv` on Bouchet. It does not exist yet.

## Episodes

Tasks: OpenDrawer, PickPlaceCounterToCabinet, TurnOnMicrowave. Seeds 1000–1009. One episode at a time on one A40.

Finished and saved, all `success: false`, `errors: []`. The arm moved in every one (`goto` 13–50, `drive` in all seven). SAM 3 answered segment requests until the job was killed.

| Seed | End | Turns | Steps / 750 |
|---|---|---|---|
| 1000 | finish | 23 | 748 |
| 1001 | turn_limit | 40 | 634 |
| 1002 | turn_limit | 40 | 649 |
| 1003 | turn_limit | 40 | 397 |
| 1004 | turn_limit | 40 | 511 |
| 1005 | turn_limit | 40 | 434 |
| 1006 | episode_over | 36 | 750 |

Seed 1007 was started and had no `result.json` when job 34908779 was cancelled, so the resume runs it again.

## GPU cancellation

Job 34908779 ran from 10:00 PM ET Fri Nov 27 and was cancelled at 11:16 PM ET. Yale's idle-GPU check treats 0% compute as an unused GPU and cancels those jobs after one hour. `jobstats` showed 0% utilization, 4.6 GB of 45 GB memory, about 80 W. The memory is SAM 3 and MuJoCo. The idle time is waiting on the hosted model.

Job 34976585 started at 4:02 PM ET Sat Nov 28 on `a1125u25n01`. The log skipped seeds 1000–1006 and started OpenDrawer seed 1007. The same check can cancel it about an hour after 4:02 PM ET. Submit `sbatch slurm/baseline.sh` again from `/home/wpg7/HexaShell` after it disappears. Do not edit that checkout while a baseline job is running: each episode is a new Python process and would pick up the edit.

A ticket is open with research.computing@yale.edu. There is no Slurm flag that turns the check off.

## Not in this baseline

`agent/hexashell/patches/run_skill_stub.patch` is not applied on Bouchet. The switch is `HEXASHELL_RUN_SKILL=1`. See `docs/hexashell_changes.md`.
