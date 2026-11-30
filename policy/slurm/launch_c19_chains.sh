#!/bin/bash
# Research C19-1 + C19-2 (multi-step table, chains): power the chain table and test the map at the first seam.
# Run on the Bouchet login node from $REPO after rsync. Seeds 2000-2094 already exist for gated_home /
# gated_home_base_oracle2 (NOTE sentence_all18_300k_v2 and earlier); this adds 2095-2394 for them, and runs
# gated_home_base_map1 on all 2000-2394, so every mode has the same ~395 scenes (invalid scenes write valid=0).
set -e
PROJ=/nfs/roberts/project/pi_dr877/ak3288
COMMON="--starts-file $PWD/policy/ladder_starts_v2.json --pointer $PROJ/checkpoints/pointer_v1/pointer.pt"
squeue -u ak3288 -h -o '%j %k' | grep -q c19 && { echo "c19 jobs already queued"; exit 1; }
# 1) extension: home and oracle2, seeds 2095-2394
CELLS="cab:gated_home fix:gated_home sink:gated_home cab:gated_home_base_oracle2 fix:gated_home_base_oracle2 sink:gated_home_base_oracle2" \
SEED0=2095 EPISODES=300 NPROC=16 NOTE=sentence_all18_300k_c19 LADDER_ARGS="$COMMON" \
  sbatch --partition=day,scavenge --cpus-per-task=32 --mem=128G --time=8:00:00 --comment=c19 --array=0-5 \
  policy/slurm/ladder_array.sbatch
# 2) map at the first seam, seeds 2000-2394
CELLS="cab:gated_home_base_map1 fix:gated_home_base_map1 sink:gated_home_base_map1" \
SEED0=2000 EPISODES=395 NPROC=16 NOTE=sentence_all18_300k_c19 LADDER_ARGS="$COMMON" \
  sbatch --partition=day,scavenge --cpus-per-task=32 --mem=128G --time=10:00:00 --comment=c19 --array=0-2 \
  policy/slurm/ladder_array.sbatch
# 3) C19-4 scene-restore control (simulator state at seams), seeds 2000-2394
CELLS="cab:gated_home_restore fix:gated_home_restore sink:gated_home_restore" \
SEED0=2000 EPISODES=395 NPROC=16 NOTE=sentence_all18_300k_c19 LADDER_ARGS="$COMMON" \
  sbatch --partition=day,scavenge --cpus-per-task=32 --mem=128G --time=10:00:00 --comment=c19 --array=0-2 \
  policy/slurm/ladder_array.sbatch
