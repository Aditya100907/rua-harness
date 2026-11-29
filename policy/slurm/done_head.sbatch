#!/bin/bash
# Explore idea 1 (Nov 29): progress / done monitor on a frozen checkpoint (policy/done_head.py).
#   CKPT=/path/ckpt_0020000.pt sbatch policy/slurm/done_head.sbatch
#SBATCH --partition=gpu_devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=done_head
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/done_head_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
F=$SCR/done_head/$(basename $(dirname $CKPT))_$(basename $CKPT .pt).npz
mkdir -p $(dirname $F)
[ -f $F ] || python -m policy.done_head features --ckpt $CKPT --out $F --stride ${STRIDE:-3}
python -m policy.done_head fit --feats $F --out ${CKPT%.pt}.progress.pt
