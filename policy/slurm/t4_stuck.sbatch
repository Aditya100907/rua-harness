#!/bin/bash
# T4 last round (policy/t4_head.py stuck): the four policies side by side on the existing T4b data. CPU.
# SCORE=1 also opens the held-out seeds and the never-trained tasks.
#SBATCH --partition=day
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=t4stuck
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/t4stuck_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh; cd $REPO
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
P=()
for r in fsc_points_3d_dist_all18 fsc_points_3d_dist_all18_seed1 fsc_points_3d_dist_all18_seed2 fs_mse_sentence_all18; do
  (set -o pipefail; python -m policy.t4_head stuck --data $PROJ/t4b/data_${r}_150000.npz ${SCORE:+--score} 2>&1 | sed "s/^/$r /") &
  P+=($!)
done
bad=0; for p in "${P[@]}"; do wait $p || bad=1; done
[ $bad = 0 ] && echo T4STUCK_DONE || { echo T4STUCK_FAILED; exit 1; }
