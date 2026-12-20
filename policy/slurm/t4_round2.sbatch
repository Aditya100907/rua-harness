#!/bin/bash
# T4 fix round 2 (policy/t4_head.py demo + fit3), one policy per array index. CPU.
#   SMOKE=1 runs 2 demos per task and no score. Without it: 200 demos per task, then out-of-fold and test scores.
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=14
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --job-name=t4r2
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/t4r2_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh; cd $REPO
R=(fsc_points_3d_dist_all18 fsc_points_3d_dist_all18_seed1 fsc_points_3d_dist_all18_seed2 fs_mse_sentence_all18)
r=${R[$SLURM_ARRAY_TASK_ID]}; D=$PROJ/t4b; TAG=${SMOKE:+smoke_}; N=$([ -n "$SMOKE" ] && echo 2 || echo 200)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in $(seq 0 6); do
  o=$D/${TAG}demo_${r}_$s.npz
  [ -f $o ] || python -m policy.t4_head demo --ckpt $PROJ/checkpoints/$r/ckpt_0150000.pt --out $o --demos $N --shard $s --nshards 7 \
    > $D/${TAG}demo_${r}_$s.log 2>&1 &
done; wait
[ $(ls $D/${TAG}demo_${r}_?.npz | wc -l) = 7 ] || { echo "DEMO_MISSING $r"; tail -n 5 $D/${TAG}demo_${r}_?.log; exit 1; }
export OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
SC=$([ -n "$SMOKE" ] && echo "--steps 50" || echo "--score")
python -m policy.t4_head fit3 --data $D/data_${r}_150000.npz $SC 2>&1 | sed "s/^/$r /" &
python -m policy.t4_head fit3 --data $D/data_${r}_150000.npz --demo $D/${TAG}demo_${r}_?.npz $SC 2>&1 | sed "s/^/$r /" &
wait; echo T4R2_DONE $r
