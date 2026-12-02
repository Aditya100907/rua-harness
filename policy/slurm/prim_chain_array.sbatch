#!/bin/bash
# Chains from primitives (policy/prim_chain.py: policy/ladder.py chains, primitive steps with oracle targets), policy on CPU: one (chain, mode) per array index, NPROC shards on one node.
#   CKPT=... NOTE=... CELLS="cab:gated_home_base_oracle2 fix:gated_home_base_oracle2 sink:gated_home_base_oracle2" \
#     EPISODES=395 LADDER_ARGS="--starts-file $REPO/policy/ladder_starts_v2.json" sbatch --array=0-2 policy/slurm/prim_chain_array.sbatch
# Env: CKPT, EPISODES (seeds SEED0..SEED0+EPISODES-1; invalid scenes are written with valid=0), NPROC (16), NOTE,
#      LADDER_ARGS (extra policy.ladder arguments, e.g. "--n-steps 2 --ens CK1 CK2 --seeds-file F").
# Output: results/parts/prim_chain_<NOTE>/<chain>_<mode>_shard*.csv
#SBATCH --partition=day
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --job-name=prim_chain
#SBATCH --requeue
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/prim_chain_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
C=($CELLS)
CELL=${C[$SLURM_ARRAY_TASK_ID]}
CHAIN=${CELL%%:*}; MODE=${CELL##*:}
EPISODES=${EPISODES:-80}; SEED0=${SEED0:-2000}; NPROC=${NPROC:-16}; NOTE=${NOTE:?set NOTE}
CKPT=${CKPT:?set CKPT}
export RUA_DRIVE_TUCK=${RUA_DRIVE_TUCK--0.10,0,-0.25}   # the paper seam rule (tuck before driving)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# scavenge can place a CPU job on a GPU node, where hardware EGL fails without a GPU allocation: use mesa's
# software EGL device there (as policy/slurm/pointer_eval_array.sbatch)
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
D=$REPO/results/parts/prim_chain_$NOTE
mkdir -p $D
echo "cell $CHAIN $MODE ckpt $CKPT seeds $SEED0+$EPISODES nproc $NPROC on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.prim_chain --ckpt $CKPT --chain $CHAIN --mode $MODE --seed0 $SEED0 --episodes $EPISODES \
    --shard $s --nshards $NPROC --device cpu --note $NOTE $LADDER_ARGS --out $D/${CHAIN}_${MODE}_shard$s.csv \
    > $D/${CHAIN}_${MODE}_shard$s.log 2>&1 &
done
wait
echo PRIM_CHAIN_DONE $CHAIN $MODE
