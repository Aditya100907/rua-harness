#!/bin/bash
# Rule-based commander, step 1: reset frames (left RGB + depth) for one task per array index, CPU.
#   TASKS="OpenDrawer TurnOnMicrowave PickPlaceCounterToCabinet" SEEDS=2000-2019,1000-1049 \
#     sbatch --array=0-2 policy/slurm/rules_frames.sbatch
# Output: $ROOT/runs/rules_commander/frames/<task>_<seed>_*. Details: policy/commander/rules.py.
#SBATCH --partition=day
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=rules_frames
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/rules_frames_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
T=($TASKS); TASK=${T[$SLURM_ARRAY_TASK_ID]}
D=${DIR:-$ROOT/runs/rules_commander/frames}
NPROC=${NPROC:-10}; mkdir -p $D
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ALL=$(python -c "from policy.commander.rules import parse_seeds; print(' '.join(map(str, parse_seeds('$SEEDS'))))")
i=0
for s in $ALL; do
  python -m policy.commander.rules frames --task $TASK --seeds $s --out $D > /dev/null 2>> $D/../frames_${TASK}.err &
  i=$((i+1)); if [ $((i % NPROC)) -eq 0 ]; then wait; fi
done
wait
echo "FRAMES_DONE $TASK $(ls $D/${TASK}_*_meta.json | wc -l)"
