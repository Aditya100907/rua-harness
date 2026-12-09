#!/bin/bash
# Submit a training run, picking partitions by length. Prints the job id.
#   bash policy/slurm/launch_train.sh RUN "train.py args"
# All runs: gpu partition, L40S or A40 (Dec 2 GPU rules), 12 h for runs <= 30k steps x grad-accum, else 2 days;
# resubmits itself if needed. ALLOW_BIG_GPU=1 (only with Adi's yes) adds gpu_h100/h200/b200. POOL=S is refused.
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
# GPU rules (Adi, Dec 2): train on the general gpu partition only, L40S or A40. No gpu_h100/gpu_h200/gpu_b200
# without his explicit yes (set ALLOW_BIG_GPU=1 only after that yes), never any priority* partition, no scavenge
# training pool. train.sbatch resubmits with the same PARTS/CONSTRAINT, so the rule holds across resubmissions.
if [ "${POOL:-}" = S ]; then
  echo "pool S (scavenge) training is off under the Dec 2 GPU rules; use the gpu partition (L40S/A40)" >&2; exit 1
fi
P=gpu; C="gpu:l40s|gpu:a40"
if [ "${ALLOW_BIG_GPU:-0}" = 1 ]; then P=gpu,gpu_h100,gpu_h200,gpu_b200; C=""; fi
T=2-00:00:00; [ "$STEPS" -le 30000 ] && T=12:00:00
RUN=$RUN ARGS="$ARGS" PARTS=$P CONSTRAINT="$C" sbatch --parsable --job-name=$RUN \
  --partition=$P ${C:+--constraint=$C} --time=$T $SB
