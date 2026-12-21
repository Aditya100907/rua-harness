#!/bin/bash
# LIBERO primitives: replay demos (contacts, targets, depth point maps), then segment. One task per array index.
#   TASKS="libero_90/KITCHEN_SCENE3_turn_on_the_stove ..." OUT=$SCR/libero_prims [EPS="0 1 2"] [NO_PM=1] \
#     sbatch --array=0-N policy/slurm/libero_prims.sbatch
# Generated demos (R1): DATA_ROOT is the gen_demos.py folder; with TASKS unset the tasks are its
# <suite>/<task>_demo.hdf5 files in sorted order (k50: 26 files, so --array=0-25). Cost: 2 cores, 16 GB = 2 SU/h
# per task on day, 0.2 on scavenge. Table: R1 (LIBERO generated demos), labels for --extra-prims-dir.
#   DATA_ROOT=$SCR/libero_gen/k50 OUT=$SCR/libero_gen/k50_prims sbatch --array=0-25 policy/slurm/libero_prims.sbatch
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=libero_prims
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/libero_prims_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
cd /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness
if [ -z "$TASKS" ] && [ -n "$DATA_ROOT" ]; then
  TASKS=$(cd $DATA_ROOT && ls libero_*/*_demo.hdf5 | sort | sed 's/_demo\.hdf5$//')
fi
T=($TASKS)
TASK=${T[$SLURM_ARRAY_TASK_ID]}
[ -n "$TASK" ] || { echo "no task for index $SLURM_ARRAY_TASK_ID (${#T[@]} tasks)"; exit 1; }
OUT=${OUT:?set OUT}
echo "task $TASK out $OUT data ${DATA_ROOT:-\$LIBERO_DATA} host $(hostname)"
python -u -m policy.libero.prims trace --tasks $TASK --out $OUT ${DATA_ROOT:+--data-root $DATA_ROOT} ${EPS:+--eps $EPS} ${NO_PM:+--no-pm} || exit 1
python -u -m policy.libero.prims segment --tasks $TASK --out $OUT ${DATA_ROOT:+--data-root $DATA_ROOT}
echo LIBERO_PRIMS_DONE $TASK
