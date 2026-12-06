#!/bin/bash
# Policy episodes with points from the pointing model (policy/eval_pointer.py, command_mode "pointer"), CPU.
#   CKPT=$PROJ/checkpoints/fsc_points_2d/ckpt_0020000.pt POINTER=$PROJ/checkpoints/pointer_v1/pointer.pt \
#     TASKS="PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave" EPISODES=50 sbatch --array=0-2 policy/slurm/pointer_eval_array.sbatch
# Extra flags in PARGS (e.g. "--place perfect" or "--text object").
#SBATCH --partition=day
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --job-name=pointer_eval
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/pointer_eval_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# scavenge can place a CPU job on a GPU node, where hardware EGL fails without a GPU allocation (Nov 29,
# job 35064843 on a1125u07n01): use mesa's software EGL device there, as scripts/vlm_strength_client.sh does
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
T=($TASKS); TASK=${T[$SLURM_ARRAY_TASK_ID]}
NPROC=${NPROC:-12}; EPISODES=${EPISODES:-50}
RUNID=$(basename $(dirname $CKPT)); STEP=$(basename $CKPT .pt | sed 's/ckpt_0*//')
NOTE=${NOTE:-${RUNID}_${STEP}_pointer_$(basename $(dirname $POINTER))}
D=$REPO/results/parts/${NOTE}_${TASK}
mkdir -p $D; [ "${RUA_RESUME:-0}" = 1 ] || rm -f $D/shard*.csv   # RUA_RESUME=1: keep shards, skip written seeds
echo "task $TASK note $NOTE on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.eval_pointer --ckpt $CKPT --pointer $POINTER --tasks $TASK --episodes $EPISODES \
    --shard $s --nshards $NPROC --out $D/shard$s.csv ${PARGS:-} > $D/shard$s.log 2>&1 &
done
wait
OUT=$REPO/results/$(date +%F)_policy_only_${NOTE}_${TASK}.csv
python - "$D" "$OUT" <<'PY'
import csv, glob, sys
rows = []
for p in sorted(glob.glob(sys.argv[1] + "/shard*.csv")):
    rows += list(csv.DictReader(open(p)))
rows.sort(key=lambda r: int(r["episode"]))
if rows:
    w = csv.DictWriter(open(sys.argv[2], "w", newline=""), fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows, {sum(int(r['success']) for r in rows)} successes -> {sys.argv[2]}")
PY
# a shard traceback fails the task (and prints it); a clean run exits 0 (the bare grep used to exit 1 when there was
# no traceback, so every clean task was reported FAILED, Dec 2)
if grep -l Traceback $D/shard*.log > /dev/null 2>&1; then tail -20 $(grep -l Traceback $D/shard*.log | head -1); exit 1; fi
exit 0
