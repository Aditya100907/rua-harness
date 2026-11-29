#!/bin/bash
# Test-time depth-noise sweep for one point-map checkpoint (docs/sim_to_real.md section 3).
# One array element per task; each element runs every level in turn through eval_array.sbatch.
#   bash policy/slurm/noise_sweep.sh /path/ckpt_0020000.pt [EPISODES]
# Levels (policy/noise/depth_noise.py SWEEP): clean, d435, d435_x2, zed2. Override with LEVELS="...".
# Results: results/<date>_policy_only_<run>_<step>_noise_<level>_<task>.csv, column depth_noise.
#SBATCH --partition=day
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=16:00:00
#SBATCH --job-name=noise
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/noise_%A_%a.out
REPO=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness
RUN=$(basename $(dirname $CKPT)); STEP=$(basename $CKPT .pt | sed 's/ckpt_0*//')
LEVELS=${LEVELS:-"clean d435 d435_x2 zed2"}
T=($TASKS); TK=${T[$SLURM_ARRAY_TASK_ID]}
for L in $LEVELS; do
  if ls $REPO/results/*_policy_only_${RUN}_${STEP}_noise_${L}_${TK}.csv >/dev/null 2>&1; then
    echo "== level $L already done, skipping"; continue
  fi
  echo "== level $L"
  NOTE=${RUN}_${STEP}_noise_${L} EVAL_ARGS="--depth-noise $L" bash $REPO/policy/slurm/eval_array.sbatch
done
