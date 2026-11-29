#!/bin/bash
# Policy alone on composite tasks with scripted subtask sentences (policy/composite.py): one task per array index,
# NPROC processes on one CPU node, each a slice of the demo scenes START..START+EPISODES-1 (policy on CPU).
#   CKPT=... NOTE=compft_60k_demo BUDGET=demo TASKS="StackBowlsCabinet KettleBoiling WashLettuce DeliverStraw PrepareCoffee" \
#     sbatch --array=0-4 policy/slurm/composite_policy_array.sbatch
# Output: results/<date>_policy_only_<NOTE>_<task>_s<start>.csv (one per slice, as the Nov 29 composite_pa runs).
#SBATCH --partition=day
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=comp_pa
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/comp_pa_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
T=($TASKS)
TASK=${T[$SLURM_ARRAY_TASK_ID]}
EPISODES=${EPISODES:-20}; START=${START:-0}; NPROC=${NPROC:-4}; BUDGET=${BUDGET:-demo}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if nvidia-smi -L > /dev/null 2>&1 && [ -z "${SLURM_JOB_GPUS:-}" ]; then   # GPU node with no GPU: software EGL
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
cd $REPO
echo "task $TASK note $NOTE budget $BUDGET ckpt $CKPT on $(hostname)"
per=$(( (EPISODES + NPROC - 1) / NPROC ))
for s in $(seq 0 $((NPROC-1))); do
  a=$((START + s * per)); n=$per
  [ $((a + n)) -gt $((START + EPISODES)) ] && n=$((START + EPISODES - a))
  [ $n -le 0 ] && continue
  out=$REPO/results/$(date +%F)_policy_only_${NOTE}_${TASK}_s$a.csv
  rm -f $out    # a requeued job starts its slice clean (composite.py appends)
  python -m policy.composite --ckpt $CKPT --tasks $TASK --start $a --episodes $n --budget $BUDGET \
    --note ${NOTE}_${TASK}_s$a > $REPO/results/parts/comp_pa_${NOTE}_${TASK}_s$a.log 2>&1 &
done
wait
echo COMP_DONE $TASK
