#!/bin/bash
# Pointing model (policy/pointer.py): train the head on $SCR/pointer, then evaluate on the held-out sets.
# One GPU (counts toward the project's 8). Submit only when `squeue -u ak3288 -t R,PD -O tres-per-job`
# shows fewer than 8 GPUs in use.
#   RUN=pointer_v1 STEPS=8000 sbatch policy/slurm/pointer_train.sbatch
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=pointer_train
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/pointer_train_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export HF_HUB_OFFLINE=1
RUN=${RUN:-pointer_v1}
OUT=$PROJ/checkpoints/$RUN
mkdir -p $OUT
echo "job $SLURM_JOB_ID on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) commit $(cat $REPO/.commit 2>/dev/null)"
python -m policy.pointer train --data $SCR/pointer --out $OUT --steps ${STEPS:-8000} --batch ${BATCH:-64} \
  --workers 7 ${EXTRA:-} 2>&1 | tee $OUT/train.log
python -m policy.pointer eval --ckpt $OUT/pointer.pt --data $SCR/pointer --out $OUT/eval_heldout.csv 2>&1 | tail -40
