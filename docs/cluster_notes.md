# Cluster notes: the scavenge partition (pool S)

Added Sun Nov 29. Adi's order: keep 8 GPUs on the regular partitions and put preemptible, resumable work on
`scavenge` on top of them.

## What scavenge is (checked Nov 29 with sinfo, scontrol, sacctmgr)
- QoS `part_scavenge`: 1 day per job (MaxWall 1-00:00:00), default time 1 h if you ask for none.
  No per-user GPU, job or submit cap (MaxTRESPU, MaxJobsPU, MaxSubmitPU all empty).
- `PreemptMode=REQUEUE`, `GraceTime=30` s, `PriorityTier=1` (lowest). A job from a higher-tier partition can take
  the node; ours gets SIGTERM, 30 s, then SIGKILL, and goes back in the queue if it was submitted with `--requeue`
  (the cluster default is `JobRequeue=0`, so the flag is needed).
- 484 GPUs: 80 l40s, 40 a40, 60 h100, 80 h200, 64 b200, 64 rtx_pro_6000_blackwell, 48 a5000, 48 rtx_5000_ada,
  plus CPU nodes. On Nov 29 about 700 jobs were pending on it, so starts are not instant.
- YCRC's rule that cancels a GPU job at 0% GPU use for an hour applies here too. Only real GPU work goes on
  scavenge GPUs: training, not CPU evaluation that happens to land on a GPU node.

## How to add work (any helper)
Add a line to `$PROJ/apollo-lab/runs/queue.txt` on Bouchet:

    S | my_run_name | --format points_2d --tasks OpenDrawer --steps 20000 --save-every 2500 ...

The watcher (`policy/slurm/watcher.sh`, every 10 minutes) launches `S` lines while my scavenge GPUs (running plus
pending) are under `SCAVENGE_CAP` (8 to start; there is no partition cap, raise it if starts are quick). These do
not count toward the regular `GPU_CAP` of 8, and regular pools A, B, C never take `S` lines.
- Only `policy.train` runs (`train.sbatch`). `libero_*` and `pointer_*` names are skipped: their sbatch files do
  not handle preemption yet.
- Keep `--save-every 2500` (the default) or smaller: a preemption loses at most the steps since the last save
  if the SIGTERM save does not finish.
- By hand: `POOL=S bash policy/slurm/launch_train.sh RUN "ARGS"` (write `S` to `checkpoints/RUN/pool.txt` first so
  the watcher resubmits it to scavenge if it dies).

## What happens on preemption
1. Slurm sends SIGTERM. `policy/train.py` catches it, saves a checkpoint and `train_state.pt` at the next step
   (both written to a temp file and renamed, so a kill mid-save leaves the last good pair), prints
   `TRAIN STOPPED at N (signal)` and exits.
   Slurm signals only the batch shell on a requeue (tested Nov 29: without forwarding, train.py trained on for
   the 30 s and was killed mid-save), so `train.sbatch` runs train.py in the background and its TERM trap
   forwards the signal.
2. `train.sbatch` keeps its log pipe open, sees the signal and does not resubmit or mark CRASHED.
3. Slurm requeues the same job id (`--requeue`, log appended with `--open-mode=append`); it starts again
   with `--resume` from `train_state.pt`. `checkpoints/RUN/jobs.txt` shows `restart=N`.
4. If the job is gone anyway (cancelled, failed requeue), watcher step 1 sees a run short of `--steps` with no
   job and resubmits it to scavenge (pool.txt says S) under `SCAVENGE_CAP`.
5. At the 1-day limit the run stops itself (`--max-hours`) and resubmits to scavenge with the same flags.

To stop a pool S run for good: `touch checkpoints/RUN/STOP`, then `scancel -n RUN`.

## Tests (Nov 29)
- `scontrol requeue` on a CPU copy of the same path (devel, `--device cpu --offline`, save every 20 steps):
  - old script (no forwarding): train.py ignored the requeue, SIGKILL after 30 s left `ckpt_0000060.tmp`;
    train_state.pt (step 40) was intact and the requeued job (same id, restart=1) resumed at 40 and finished.
  - fixed script: `TRAIN STOPPED at 40 (signal)`, train_state.pt written 6 s after the requeue, no resubmit,
    no CRASHED; the requeued job resumed from step 40 (`checkpoints/scavtest_cpu2/jobs.txt`).
- GPU test on scavenge itself (`scavtest_points_2d`, 3k steps): queued; scavenge had about 700 pending jobs.
- gpu_b200 QOS (part_gpu_b200): at most 6 jobs per user, 16 GPUs (seen Nov 30). A job asking only for b200 beyond that waits with QOSMaxJobsPerUserLimit.
