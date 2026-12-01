#!/bin/bash
# Submit a training run, picking partitions by length. Prints the job id.
#   bash policy/slurm/launch_train.sh RUN "train.py args"
# Short runs (<= 30k steps x grad-accum): gpu partition, L40S or A40 (48 GB), 8 h, resubmits itself if needed.
# POOL=S (env): the scavenge partition, preemptible, requeued on preemption (watcher pool S).
# Long runs: whichever of gpu_h100, gpu_b200, gpu_h200 starts first, 2 days, resubmits itself.
RUN=$1; ARGS=$2
REPO=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness
STEPS=$(echo "$ARGS" | grep -o -- '--steps [0-9]*' | awk '{print $2}'); STEPS=${STEPS:-20000}
# --grad-accum N makes each step N micro-batches long, so route by micro-batch count (Nov 29, MeanFlow ladder)
ACC=$(echo "$ARGS" | grep -o -- '--grad-accum [0-9]*' | awk '{print $2}'); STEPS=$((STEPS * ${ACC:-1}))
mkdir -p /nfs/roberts/project/pi_dr877/ak3288/checkpoints/$RUN
echo "$ARGS" > /nfs/roberts/project/pi_dr877/ak3288/checkpoints/$RUN/args.txt
# LIBERO runs (name libero_*): policy.libero.train through libero_train.sbatch, same partitions and resubmission
SB=$REPO/policy/slurm/train.sbatch
[[ $RUN == libero_* ]] && SB=$REPO/policy/slurm/libero_train.sbatch
# pointing model runs (name pointer_*): policy.pointer through pointer_train.sbatch (docs/pointing_model.md)
[[ $RUN == pointer_* ]] && SB=$REPO/policy/slurm/pointer_train.sbatch
if [ "${POOL:-}" = S ] && [ "$SB" != "$REPO/policy/slurm/train.sbatch" ]; then
  echo "pool S takes policy.train runs only ($RUN uses $(basename $SB), which does not handle preemption)" >&2; exit 1
elif [ "${POOL:-}" = S ]; then
  # pool S: scavenge, preemptible, any GPU with >= 40 GB (training takes about 28 GB; a5000 and rtx_5000_ada are
  # too small), 1 day (the partition's limit). --requeue: a preempted job is put back in the queue under the same
  # id and resumes from train_state.pt (train.sbatch, docs/cluster_notes.md).
  C="gpu:l40s|gpu:a40|gpu:h100|gpu:h200|gpu:b200|gpu:rtx_pro_6000_blackwell"
  X="--requeue --open-mode=append"
  RUN=$RUN ARGS="$ARGS" PARTS=scavenge CONSTRAINT="$C" SB_EXTRA="$X" sbatch --parsable --job-name=$RUN \
    --partition=scavenge --constraint="$C" $X --time=1-00:00:00 $SB
elif [ "$STEPS" -le 30000 ]; then
  # short runs (Nov 30): any >= 40 GB GPU on the regular partitions; l40s/a40 alone sat behind held nodes for hours
  C="gpu:l40s|gpu:a40|gpu:h100|gpu:h200|gpu:b200|gpu:rtx_pro_6000_blackwell"
  P=gpu,gpu_h100,gpu_h200,gpu_b200
  RUN=$RUN ARGS="$ARGS" PARTS=$P CONSTRAINT="$C" sbatch --parsable --job-name=$RUN \
    --partition=$P --constraint="$C" --time=08:00:00 $SB
else
  RUN=$RUN ARGS="$ARGS" PARTS=gpu_h100,gpu_b200,gpu_h200 sbatch --parsable --job-name=$RUN \
    --partition=gpu_h100,gpu_b200,gpu_h200 $SB
fi
