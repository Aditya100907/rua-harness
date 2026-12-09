#!/bin/bash
# LIBERO pilot scoring (Gate 2): per array index one libero_90 task from TASKS_FILE; arm A (whole-task 3D command,
# policy.libero.eval) and arm P (scripted primitive sequence, oracle targets and termination, policy.libero.prim_eval
# seq) on the same benchmark init states 0..EPISODES-1. VIDEO = episodes saved as mp4 per arm.
#   CKPT_A=... CKPT_P=... TASKS_FILE=... EPISODES=3 VIDEO=3 NOTE=pilot3 sbatch --array=0-12 policy/slurm/libero_pilot_eval.sbatch
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --job-name=libero_peval
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/libero_peval_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# scavenge can place this CPU job on a GPU node, where hardware EGL fails without a GPU allocation: use mesa's
# software EGL device there (same fix as eval_array.sbatch, Nov 30)
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
T=($(cat $TASKS_FILE)); KEY=${T[$SLURM_ARRAY_TASK_ID]}; SUITE=${KEY%%/*}; NAME=${KEY#*/}
# fail loudly (sacct FAILED) on an unreadable or relative TASKS_FILE: libero_common.sh cds to runs/libero (Dec 8)
[[ -n "$KEY" ]] || { echo "no task at index $SLURM_ARRAY_TASK_ID in TASKS_FILE=$TASKS_FILE (use an absolute path)"; exit 2; }
EPISODES=${EPISODES:-3}; VIDEO=${VIDEO:-$EPISODES}; NPROC=${NPROC:-3}; NOTE=${NOTE:-pilot}
TID=$(python -c "
from policy.libero import sim
n=[sim.task_info('$SUITE',i)['name'] for i in range(sim.n_tasks('$SUITE'))]; print(n.index('$NAME'))")
echo "task $KEY tid $TID episodes $EPISODES on $(hostname)"
D=$REPO/results/parts/libero_pilot_${NOTE}_${NAME}
mkdir -p $D
for s in $(seq 0 $((NPROC-1))); do
  [[ "${ARMS:-AP}" == *A* ]] && python -m policy.libero.eval --ckpt $CKPT_A --suite $SUITE --tasks $TID --episodes $EPISODES --device cpu \
    --shard $s --nshards $NPROC --video $VIDEO --out $D/A_shard$s.csv > $D/A_shard$s.log 2>&1 &
  [[ "${ARMS:-AP}" == *P* ]] && python -m policy.libero.prim_eval --ckpt $CKPT_P --prims-dir $PRIMS_DIR --task $KEY --mode seq --episodes $EPISODES \
    --device cpu --shard $s --nshards $NPROC --video $VIDEO ${PARGS_P:-} --out $D/P_shard$s.csv > $D/P_shard$s.log 2>&1 &
done
wait
python - <<PY
import csv, glob
for arm in "${ARMS:-AP}":
    rows = [r for f in sorted(glob.glob("$D/" + arm + "_shard*.csv")) for r in csv.DictReader(open(f))]
    k = sum(int(r["success"]) for r in rows)
    print(f"ARM {arm} $NAME {k}/{len(rows)}", "failed_at:", [r.get("failed_at", "") for r in rows if r["success"] == "0"])
PY
