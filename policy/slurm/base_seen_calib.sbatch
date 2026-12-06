#!/bin/bash
# Perceived handle offsets at stock OpenCabinet / OpenDrawer resets for ladder mode gated_home_base_seen
# (policy/base_seen.py calibrate). CPU. Writes policy/ladder_seen_offsets.json in the cluster checkout
# (copy it back to the Mac and commit). CALIB_ARGS: e.g. "--tasks TurnOnMicrowave PickPlaceCounterToCabinet --merge".
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --job-name=seen_calib
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/seen_calib_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python -m policy.base_seen calibrate --pointer $PROJ/checkpoints/pointer_v1/pointer.pt --resets ${RESETS:-20} \
  --out $REPO/policy/ladder_seen_offsets.json $CALIB_ARGS
