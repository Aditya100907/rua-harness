#!/bin/bash
# Submit a training run, picking partitions by length. Prints the job id.
#   bash policy/slurm/launch_train.sh RUN "train.py args"
# Short runs (<= 30k steps x grad-accum): gpu partition, L40S or A40 (48 GB), 8 h, resubmits itself if needed.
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
if [ "$STEPS" -le 30000 ]; then
  RUN=$RUN ARGS="$ARGS" PARTS=gpu CONSTRAINT="gpu:l40s|gpu:a40" sbatch --parsable --job-name=$RUN \
    --partition=gpu --constraint="gpu:l40s|gpu:a40" --time=08:00:00 $SB
else
  RUN=$RUN ARGS="$ARGS" PARTS=gpu_h100,gpu_b200,gpu_h200 sbatch --parsable --job-name=$RUN \
    --partition=gpu_h100,gpu_b200,gpu_h200 $SB
fi
