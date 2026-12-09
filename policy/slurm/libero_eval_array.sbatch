#!/bin/bash
# LIBERO evaluation on CPU (day): one array element per task id, NPROC processes per element, each a shard
# of the episodes. Merges the shards into results/<date>_libero_<suite>_<note>_task<id>.csv.
#   CKPT=$PROJ/checkpoints/libero_points_2d/ckpt_0060000.pt SUITE=libero_spatial EPISODES=50 \
#     sbatch --array=0-9 policy/slurm/libero_eval_array.sbatch
# LIBERO-PRO (eval --pro): SUITE=libero_goal_swap EXTRA=--pro EPISODES=10 NPROC=10 sbatch --array=0 ...
# VIDEO=all records every shard's episodes (the look-first pilot).
#SBATCH --partition=day
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --job-name=libero_eval
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/libero_eval_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
TID=$SLURM_ARRAY_TASK_ID; SUITE=${SUITE:-libero_spatial}; EPISODES=${EPISODES:-50}; NPROC=${NPROC:-10}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
# scavenge can place this CPU job on a GPU node, where hardware EGL fails without a GPU allocation (Dec 5:
# "Cannot initialize a EGL device display" on a1125u09n01): use mesa's software EGL device there, as eval_array.sbatch
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
RUNID=$(basename $(dirname $CKPT)); STEP=$(basename $CKPT .pt | sed 's/ckpt_0*//')
NOTE=${NOTE:-${RUNID}_${STEP}}
D=$REPO/results/parts/libero_${SUITE}_${NOTE}_task${TID}
mkdir -p $D; rm -f $D/shard*.csv
echo "suite $SUITE task $TID note $NOTE ckpt $CKPT nproc $NPROC on $(hostname) (CPU)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.libero.eval --ckpt $CKPT --suite $SUITE --tasks $TID --episodes $EPISODES --device cpu \
    --shard $s --nshards $NPROC --video $([ "${VIDEO:-}" = all ] && echo $EPISODES || { [ $s -eq 0 ] && echo 1 || echo 0; }) \
    --out $D/shard$s.csv ${EXTRA:-} \
    > $D/shard$s.log 2>&1 &
done
wait
python - <<PY
import csv, glob
rows = []
for f in sorted(glob.glob("$D/shard*.csv")):
    rows += list(csv.DictReader(open(f)))
rows = sorted({(r["task"], r["episode"]): r for r in rows}.values(), key=lambda r: int(r["episode"]))
if len(rows) != $EPISODES:
    print(f"EVAL_INCOMPLETE task $TID: {len(rows)} of $EPISODES episodes")
out = "$REPO/results/$(date +%F)_libero_${SUITE}_${NOTE}_task${TID}.csv"
if rows:
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"EVAL_DONE $SUITE task $TID {sum(int(r['success']) for r in rows)}/{len(rows)} -> {out}")
PY
grep -h "Error\|Traceback" $D/shard*.log | head -5
