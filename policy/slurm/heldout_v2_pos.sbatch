#!/bin/bash
# Split v2: frame-0 object positions of the pick-like tasks' demos (policy/heldout.py v2-positions).
#   sbatch --array=0-35 policy/slurm/heldout_v2_pos.sbatch     (6 tasks x 6 chunks of 100)
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --job-name=ho2pos
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/ho2pos_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
T=(${TASKS:-CoffeeSetupMug PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceDrawerToCounter PickPlaceSinkToCounter PickPlaceToasterToCounter})
N=${NCHUNK:-6}
TASK=${T[$((SLURM_ARRAY_TASK_ID / N))]}; C=$((SLURM_ARRAY_TASK_ID % N))
python -m policy.heldout v2-positions --task $TASK --chunk $C --chunk-size 100 2>&1 | grep -v WARN
