#!/bin/bash
# After a self_collect_array job: build the virtual tasks and queue the two fine-tunes (own successes + demos,
# and the demos-only control with the same steps). Run as a CPU job with a dependency on the collection:
#   CMD="TAG=r1 RAW=\$SCR/selfimprove_raw/r1 INIT=.../ckpt_0020000.pt POOL_Q=A bash $REPO/policy/slurm/self_improve_round.sh" \
#     sbatch --dependency=afterany:<collect job> policy/slurm/cpu_job.sbatch
set -u
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
TASKS=${TASKS:-"PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave"}
MAX=${MAX:-200}; STEPS=${STEPS:-5000}; POOL_Q=${POOL_Q:-A}
SELF=""
for t in $TASKS; do
  python -m policy.self_collect build --raw $RAW --task $t --tag $TAG --max $MAX || exit 1
  SELF="$SELF ${t}__self_${TAG}"
done
COMMON="--format sentence --tasks $TASKS --steps $STEPS --batch 64 --save-every 2500 --cams left wrist --quantiles dataset --objective mse --episodes-json $ROOT/runs/smoke_train_minus50.json --init-from $INIT --lr-head 3e-5 --lr-vision 1.5e-5 --warmup 250 --seed 0"
Q=$ROOT/runs/queue.txt
{
  echo "# Self-improvement round $TAG (helper): fine-tune $(basename $(dirname $INIT)) $(basename $INIT) for $STEPS steps on demos + own successes (up to $MAX per task, seeds 5000+), and the demos-only control (same steps, one change: --self-tasks)"
  echo "$POOL_Q | si_${TAG}_self | $COMMON --self-tasks$SELF"
  echo "$POOL_Q | si_${TAG}_democtrl | $COMMON"
} >> $Q
echo "queued si_${TAG}_self and si_${TAG}_democtrl"
