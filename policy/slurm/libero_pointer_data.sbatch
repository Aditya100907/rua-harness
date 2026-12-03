#!/bin/bash
# LIBERO pointer samples (policy/libero/pointer_data.py), Table 3 full system v2. CPU only.
# Indices 0..NS-1: train, task shards (NS from NSHARDS, default 15). NS: heldout_seen. NS+1: val_unseen.
#   OUT=$SCR/pointer_libero NSHARDS=15 sbatch --array=0-16 policy/slurm/libero_pointer_data.sbatch
#   test: OUT=$SCR/pointer_libero_test LIMIT=2 NSHARDS=1 sbatch --array=0-2 ...
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --job-name=libero_pointer_data
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/libero_pointer_data_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
export OMP_NUM_THREADS=2
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
cd $REPO
NS=${NSHARDS:-15}; i=$SLURM_ARRAY_TASK_ID; L=${LIMIT:-0}
echo "index $i of $NS train shards, out $OUT, limit $L, on $(hostname)"
if [ $i -lt $NS ]; then
  python -m policy.libero.pointer_data --set train --shard $i --nshards $NS --limit $L --out $OUT
elif [ $i -eq $NS ]; then
  python -m policy.libero.pointer_data --set heldout_seen --limit $L --out $OUT
else
  python -m policy.libero.pointer_data --set val_unseen --limit $L --out $OUT
fi
