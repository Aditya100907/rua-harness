#!/bin/bash
# Wait for a checkpoint, then submit ladder cells on it (research D25: 3D seeds 1-2 on cab + sink chains at 150k).
#   RUN=fsc_points_3d_dist_all18_seed1 STEP=0150000 CELLS="cab:gated_home_base_oracle2 sink:gated_home_base_oracle2" \
#     NOTE=d25_3d_all18_seed1_150k sbatch policy/slurm/ladder_when_ready.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=ladder_wait
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/ladder_wait_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
F=$PROJ/checkpoints/$RUN/ckpt_$STEP.pt
until [ -f $F ]; do sleep 300; done
sleep 120
cd $REPO
n=$(echo $CELLS | wc -w)
CKPT=$F CELLS="$CELLS" SEED0=${SEED0:-2000} EPISODES=${EPISODES:-395} NPROC=12 NOTE=$NOTE \
  LADDER_ARGS="--starts-file $REPO/policy/ladder_starts_v2.json ${EXTRA:-}" sbatch --parsable --export=ALL \
  --partition=day,scavenge,week --cpus-per-task=16 --mem=128G --time=12:00:00 --array=0-$((n-1)) \
  policy/slurm/ladder_array.sbatch
