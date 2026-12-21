#!/bin/bash
# Full system v2 on RoboCasa chains (Table 3, policy/full_system_robocasa.py). CPU only. One chain per job.
#   CMD=plan|episode|alone CHAIN=cab BASE=oracle|seen EPISODES=1 ARGS="--video 1" NOTE=rc_g2 sbatch policy/slurm/full_system_robocasa.sbatch
#SBATCH --job-name=fsv2_rc
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/fsv2_rc_%j.out
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
module load ycrc-llm >/dev/null 2>&1; echo "endpoint ${OPENAI_BASE_URL:-none}"
export RUA_DRIVE_TUCK=${RUA_DRIVE_TUCK--0.10,0,-0.25}      # the paper seam rule (home, tuck, drive, home)
export RUA_STEP_POINTER_FACE=${RUA_STEP_POINTER_FACE-1}     # D23 rule: cabinet place point from the cabinet face (the pointer misses inside cabinets, ~90 cm; gate 1d saw 93-98 cm)
export HF_HUB_OFFLINE=1
CKPT=${CKPT:-$PROJ/checkpoints/fsc_points_3d_dist_all18/ckpt_0150000.pt}
POINTER=${POINTER:-$PROJ/checkpoints/pointer_v1/pointer.pt}
EPDIR=$SCR/full_system_robocasa/$NOTE
cd $REPO
echo "cmd $CMD chain $CHAIN base ${BASE:-oracle} episodes ${EPISODES:-1} note $NOTE ckpt $CKPT on $(hostname)"
python -m policy.full_system_robocasa $CMD --chain $CHAIN --base ${BASE:-oracle} --episodes ${EPISODES:-1} \
  --seed0 ${SEED0:-2000} --ckpt $CKPT --pointer $POINTER --epdir $EPDIR \
  --out $REPO/results/parts/fsv2rc_${NOTE}_${CHAIN}${OUTTAG:+_$OUTTAG}.csv --note $NOTE ${ARGS:-}
