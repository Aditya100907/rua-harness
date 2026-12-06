#!/bin/bash
# Scripted retries (policy/retries.py) or seam factor (policy/seam.py) on CPUs, one array element per task,
# NPROC shard processes per element (2 torch threads each). Resumable: each shard skips finished episodes.
#   MODE=retries TASKS="$ALL_TASKS" EPISODES=50 sbatch --array=0-17 policy/slurm/retries_array.sbatch
#   MODE=seam TASKS="KettleBoiling ..." EPISODES=50 sbatch --array=0-4 policy/slurm/retries_array.sbatch
#   MODE=test CMD="python -m ..." sbatch policy/slurm/retries_array.sbatch
#SBATCH --partition=scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --job-name=retries
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/retries_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# scavenge can place a CPU job on a GPU node, where hardware EGL fails without a GPU allocation: software EGL
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
cd $REPO
CK=${CK:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
OUT=${OUT:-$ROOT/runs/retries}
mkdir -p $OUT
if [ "$MODE" = test ]; then echo "$CMD"; eval "$CMD"; exit; fi
T=($TASKS); TASK=${T[${SLURM_ARRAY_TASK_ID:-0}]}
NPROC=${NPROC:-12}; EPISODES=${EPISODES:-50}
echo "$MODE $TASK $EPISODES episodes, $NPROC shards, $(hostname)"
for s in $(seq 0 $((NPROC - 1))); do
  if [ "$MODE" = seam ]; then
    python -m policy.seam --ckpt $CK --tasks $TASK --episodes $EPISODES --shard $s --nshards $NPROC --threads 2 \
      --out $OUT/seam_${TASK}_s$s.csv > $OUT/seam_${TASK}_s$s.log 2>&1 &
  else
    python -m policy.retries --ckpt $CK --tasks $TASK --episodes $EPISODES --shard $s --nshards $NPROC --threads 2 \
      ${EXTRA} --out $OUT/${MODE}_${TASK}_s$s.csv > $OUT/${MODE}_${TASK}_s$s.log 2>&1 &
  fi
done
wait
echo done $(date)
