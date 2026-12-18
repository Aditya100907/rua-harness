#!/bin/bash
# T1d retry test (Xiatao, Dec 18): rerun each failed episode of a scored run from the same start (env seed) with the
# policy noise seeded seed + k, k in OFFSETS. One array element per task; resumable (RUA_RESUME skips done seeds).
#   CKPT=... SRC=<results note, e.g. mf1a_mfx_r2_full_all18_197337> OUT=$PROJ/t1d/<name> TASKS="$ALL_TASKS" \
#     sbatch --array=0-17%6 policy/slurm/retry_array.sbatch
#SBATCH --partition=scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=retry
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/retry_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 RUA_RESUME=1
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
echo "HOST $(hostname) $(sinfo -N -n $(hostname -s) -h -o %f 2>/dev/null | grep -o "cpugen:[a-z]*" | head -1)"   # CPU generation changes rollouts (Dec 18)
cd $REPO
T=($TASKS); TASK=${T[$SLURM_ARRAY_TASK_ID]}
OUT=${OUT:?}; mkdir -p $OUT || exit 1
SRCF=$(ls -t $REPO/results/*_policy_only_${SRC:?}_${TASK}.csv 2>/dev/null | head -1)
[ -n "$SRCF" ] || { echo "no source CSV for $SRC $TASK"; exit 2; }
FAILS=$(python -c "
import csv; seen = {}
for r in csv.DictReader(open('$SRCF')):
    seen.setdefault(int(r['seed']), r['success'])
print(' '.join(str(s) for s, v in sorted(seen.items()) if v == '0'))")
echo "$TASK: $(echo $FAILS | wc -w) failed seeds from $SRCF"
[ -n "$FAILS" ] || { echo "no failures"; exit 0; }
# a requeue may land on another CPU generation: keep the element on one (partial output moved aside, never deleted)
GEN=$(sinfo -N -n $(hostname -s) -h -o %f 2>/dev/null | grep -o "cpugen:[a-z]*" | head -1)
if [ -f $OUT/${TASK}.gen ] && [ "$(cat $OUT/${TASK}.gen)" != "$GEN" ]; then
  A=$OUT/moved_$(cat $OUT/${TASK}.gen | cut -d: -f2)_$(date +%s); mkdir -p $A
  mv $OUT/${TASK}_k* $A/ 2>/dev/null; echo "CPU gen changed: moved partial $TASK output to $A"
fi
echo "$GEN" > $OUT/${TASK}.gen
NPROC=${NPROC:-8}
run_k() {   # $1 offset, $2.. seeds
  local k=$1; shift
  for s in $(seq 0 $((NPROC - 1))); do
    python -m policy.eval --ckpt $CKPT --tasks $TASK --episodes ${EPISODES:-50} --seed0 1000 --only-seeds "$@" \
      --policy-seed-offset $k --shard $s --nshards $NPROC --video 0 ${EVAL_ARGS:-} \
      --outdir $OUT/media_k$k --out $OUT/${TASK}_k${k}_shard$s.csv > $OUT/${TASK}_k${k}_shard$s.log 2>&1 &
  done
  wait
}
# research file 397: one element, one node. Offset 0 reruns the original failures on this node (hardware floor =
# those that now succeed); offsets 1-3 run only on the episodes that failed again at offset 0.
OFFSETS=${OFFSETS:-0 1 2 3}
for k in $OFFSETS; do
  if [ "$k" != 0 ] && ls $OUT/${TASK}_k0_shard*.csv > /dev/null 2>&1; then
    SEEDS=$(python -c "
import csv, glob; seen = {}
for f in glob.glob('$OUT/${TASK}_k0_shard*.csv'):
    for r in csv.DictReader(open(f)):
        if r.get('success') in ('0', '1'): seen.setdefault(int(r['seed']), r['success'])
print(' '.join(str(s) for s, v in sorted(seen.items()) if v == '0'))")
  else
    SEEDS=$FAILS
  fi
  [ -n "$SEEDS" ] || { echo "offset $k: no seeds"; continue; }
  echo "offset $k: $(echo $SEEDS | wc -w) seeds"
  run_k $k $SEEDS
done
echo "RETRY_DONE $TASK $(cat $OUT/${TASK}_k*_shard*.csv 2>/dev/null | grep -c ",[01],") rows"
