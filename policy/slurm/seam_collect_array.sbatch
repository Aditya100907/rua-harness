#!/bin/bash
# Seam homing data (policy/seam_collect.py), policy on CPU. One array element = one (chain, block) of PER seeds,
# NPROC shards on one node. CELLS "chain:block ..." in array order; seeds SEED0 + block*PER .. + PER-1.
#   CKPT=.../ckpt_0300000.pt OUT=$SCR/seamhome_raw/r1 SEED0=6000 PER=96 \
#     CELLS="cab:0 cab:1 sink:0 ..." sbatch --array=0-N policy/slurm/seam_collect_array.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --job-name=seamcollect
#SBATCH --requeue
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/seamcollect_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if nvidia-smi -L > /dev/null 2>&1; then     # CPU job on a GPU node: software EGL (as ladder_array.sbatch)
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
C=($CELLS)
CELL=${C[$SLURM_ARRAY_TASK_ID]}
CHAIN=${CELL%%:*}; B=${CELL##*:}
NPROC=${NPROC:-12}; PER=${PER:-96}; SEED0=${SEED0:-6000}
S0=$((SEED0 + B*PER))
LOGD=$OUT/logs/${CHAIN}_b$B; mkdir -p $LOGD
echo "chain $CHAIN block $B seeds $S0..$((S0+PER-1)) ckpt $CKPT on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.seam_collect --ckpt $CKPT --chain $CHAIN --seed0 $S0 --episodes $PER --shard $s --nshards $NPROC \
    --note seamhome --out $OUT $SEAM_ARGS > $LOGD/shard$s.log 2>&1 &
done
wait
grep -l Traceback $LOGD/*.log && echo "SOME SHARDS FAILED"
echo "SEAMCOLLECT_DONE $CHAIN b$B saved $(ls $OUT/*/seed*_$CHAIN.npz 2>/dev/null | wc -l)"
