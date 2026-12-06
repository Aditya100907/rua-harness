#!/bin/bash
# points_2d labels for LIBERO demos (policy/libero/label_points.py), CPU, no rendering.
#   sbatch policy/slurm/libero_label.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=libero_label
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/libero_label_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
python -m policy.libero.label_points --suites ${SUITES:-libero_spatial libero_object} \
  --out ${OUT:-$SCR/labels_libero} ${N:+--n $N} 2>&1 | grep -v -i warning
