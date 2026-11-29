#!/bin/bash
# Depth-noise sweep for one point-map checkpoint: one CPU array on `day`, one element per smoke task.
#   bash policy/slurm/noise_sweep.sh /path/ckpt_0020000.pt [EPISODES]
# The watcher (step 2c) calls this once for the final checkpoint of every points_3d / points_3d_dist run.
CKPT=$1; EPS=${2:-50}
REPO=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness
TASKS=${TASKS:-"PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave"}
N=$(echo $TASKS | wc -w)
CKPT=$CKPT TASKS="$TASKS" EPISODES=$EPS sbatch --parsable --job-name=noise_$(basename $(dirname $CKPT)) \
  --array=0-$((N-1)) $REPO/policy/slurm/noise_sweep_array.sbatch
