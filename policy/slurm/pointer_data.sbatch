#!/bin/bash
# Pointing-model samples (policy/pointer_data.py), one array index per (task, set, shard).
#   sbatch --array=0-56 policy/slurm/pointer_data.sbatch
# Indices 0-50: training, 17 tasks (not NavigateKitchen) x 3 shards. 51-53: heldout_seen (smoke tasks).
# 54-56: val_unseen (the three pick tasks with a v2 validation pool).
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --job-name=pointer_data
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/pointer_data_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=2
OUT=$SCR/pointer
TASKS=($(echo $ALL_TASKS | tr ' ' '\n' | grep -v NavigateKitchen))
i=$SLURM_ARRAY_TASK_ID
if [ $i -lt 51 ]; then
  T=${TASKS[$((i / 3))]}; S=$((i % 3))
  python -m policy.pointer_data --task $T --set train --shard $S --nshards 3 --out $OUT/train/${T}_$S.pkl
elif [ $i -lt 54 ]; then
  SM=(PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave); T=${SM[$((i - 51))]}
  python -m policy.pointer_data --task $T --set heldout_seen --out $OUT/heldout_seen/$T.pkl
else
  PP=(PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceSinkToCounter); T=${PP[$((i - 54))]}
  python -m policy.pointer_data --task $T --set val_unseen --out $OUT/val_unseen/$T.pkl
fi
