#!/bin/bash
# LIBERO primitives: replay demos (contacts, targets, depth point maps), then segment. One task per array index.
#   TASKS="libero_90/KITCHEN_SCENE3_turn_on_the_stove ..." OUT=$SCR/libero_prims [EPS="0 1 2"] [NO_PM=1] \
#     sbatch --array=0-N policy/slurm/libero_prims.sbatch
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=libero_prims
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/libero_prims_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
cd /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness
T=($TASKS)
TASK=${T[$SLURM_ARRAY_TASK_ID]}
OUT=${OUT:?set OUT}
echo "task $TASK out $OUT host $(hostname)"
python -u -m policy.libero.prims trace --tasks $TASK --out $OUT ${EPS:+--eps $EPS} ${NO_PM:+--no-pm} || exit 1
python -u -m policy.libero.prims segment --tasks $TASK --out $OUT
echo LIBERO_PRIMS_DONE $TASK
