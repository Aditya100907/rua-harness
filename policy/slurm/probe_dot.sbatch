#!/bin/bash
# P-3 linear probe on one checkpoint (CPU): CKPT=... OUT=... [ARGS="..."] sbatch policy/slurm/probe_dot.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --job-name=probe_dot
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/probe_dot_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
cd $REPO
echo "CKPT=$CKPT OUT=$OUT ARGS=$ARGS commit=$(cat $REPO/.commit 2>/dev/null)"
python -u -m policy.probe_dot --ckpt "$CKPT" --out "$OUT" $ARGS
