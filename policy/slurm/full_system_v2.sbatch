#!/bin/bash
# Full system v2 on LIBERO-10 (Table 3, docs/full_system_v2.md). CPU only. One job, one subcommand:
#   CMD=check|plan|point|step|episode TASKS="0 2 3" SCENES=5 ARGS="..." NOTE=g1e sbatch policy/slurm/full_system_v2.sbatch
# plan / episode load ycrc-llm (Yale's hosted Qwen, free) for OPENAI_BASE_URL and OPENAI_API_KEY.
#SBATCH --job-name=fsv2
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/fsv2_%j.out
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
case "$CMD" in plan|episode) module load ycrc-llm >/dev/null 2>&1; echo "endpoint ${OPENAI_BASE_URL:-none}";; esac
CKPT=${CKPT:-$PROJ/checkpoints/libero_pilot_A_mse/ckpt_0010000.pt}
POINTER=${POINTER:-$PROJ/checkpoints/pointer_v1/pointer.pt}
EPDIR=$SCR/full_system_v2/$NOTE
cd $REPO
echo "cmd $CMD tasks $TASKS scenes ${SCENES:-5} note $NOTE ckpt $CKPT pointer $POINTER on $(hostname)"
python -m policy.libero.full_system $CMD --tasks $TASKS --scenes ${SCENES:-5} --ckpt $CKPT --pointer $POINTER \
  --epdir $EPDIR --out $REPO/results/parts/fsv2_${NOTE}.csv --note $NOTE ${ARGS:-}
