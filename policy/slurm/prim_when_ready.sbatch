#!/bin/bash
# Primitives pilot: wait for RUN's STEP checkpoint, then submit its scoring (policy/prim_eval.py):
#   (a) demo, (c) seq target + all_new, (b) rand 15 cm (full budget, uncensored closest distance); and (b) for the whole-task control CONTROL (--whole).
#   RUN=prim_3d_smoke STEP=20000 CONTROL=fsc_points_3d_dist sbatch policy/slurm/prim_when_ready.sbatch
#SBATCH --partition=day,week
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=prim_wait
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/prim_wait_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
CKD=$PROJ/checkpoints
S=$(printf %07d ${STEP:-20000})
C=$CKD/$RUN/ckpt_$S.pt
TASKS=${TASKS:-PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave}
NT=$(echo $TASKS | wc -w)
until [ -f $C ]; do sleep 120; done
sleep 60       # let the save finish
cd $REPO
A="--array=0-$((NT-1))"
for MODE in demo seq; do
  CKPT=$C MODE=$MODE TASKS="$TASKS" sbatch $A --export=ALL policy/slurm/prim_eval_array.sbatch
done
CKPT=$C MODE=seq SCENES=all_new TASKS="$TASKS" sbatch $A --export=ALL policy/slurm/prim_eval_array.sbatch
CKPT=$C MODE=rand TASKS="$TASKS" PRIM_ARGS=--full-budget sbatch $A --export=ALL policy/slurm/prim_eval_array.sbatch
if [ -n "${CONTROL:-}" ]; then
  CC=$CKD/$CONTROL/ckpt_$S.pt
  CKPT=$CC MODE=rand TASKS="$TASKS" NOTE=prim_rand_whole_${CONTROL}_${STEP} PRIM_ARGS="--whole --full-budget" sbatch $A --export=ALL policy/slurm/prim_eval_array.sbatch
fi
echo "$(date) submitted scoring for $C"
