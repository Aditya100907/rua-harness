#!/bin/bash
# Primitives track scoring (policy/prim_eval.py): one task per array index, NPROC CPU shards.
#   CKPT=... MODE=demo|seq TASKS="PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave" [SCENES=all_new] \
#     sbatch --array=0-2 policy/slurm/prim_eval_array.sbatch
# demo: held-out demos EPS (default: the last 50 of each task); seq: EPISODES seeds from SEED0 (default 50 from 1000).
#SBATCH --partition=day,week,scavenge
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --job-name=prim_eval
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/prim_eval_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
T=($TASKS)
TASK=${T[$SLURM_ARRAY_TASK_ID]}
NPROC=${NPROC:-12}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
[ -n "${SCENES:-}" ] && export RUA_SCENES=$SCENES
RUNID=$(basename $(dirname $CKPT)); STEP=$(basename $CKPT .pt | sed 's/ckpt_0*//')
NOTE=${NOTE:-prim_${MODE}_${SCENES:-target}_${RUNID}_${STEP}}
if [ "$MODE" = demo ] && [ -z "${EPS:-}" ]; then
  N=$(python -c "from policy import paths; from policy.extract_frames import episode_lengths; print(len(episode_lengths(paths.task_dir('$TASK'))))")
  EPS=$((N - 50))-$((N - 1))
fi
D=$REPO/results/parts/${NOTE}_${TASK}
mkdir -p $D; rm -f $D/shard*.csv
echo "task $TASK mode $MODE note $NOTE eps ${EPS:-} scenes ${SCENES:-target} on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.prim_eval --ckpt $CKPT --tasks $TASK --mode $MODE --eps ${EPS:-0-0} --episodes ${EPISODES:-50} \
    --seed0 ${SEED0:-1000} ${PRIM_ARGS:-} --shard $s --nshards $NPROC --out $D/shard$s.csv > $D/shard$s.log 2>&1 &
done
wait
python - <<PY
import csv, glob
rows = [r for f in sorted(glob.glob("$D/shard*.csv")) for r in csv.DictReader(open(f))]
out = "$REPO/results/$(date +%F)_prim_${NOTE}_${TASK}.csv"
if rows:
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
by = {}
for r in rows:
    k = r["primitive"] if "$MODE" == "demo" else "task"
    by.setdefault(k, []).append(int(r["ok"]))
print("$TASK", {k: f"{sum(v)}/{len(v)}" for k, v in by.items()}, "->", out)
PY
