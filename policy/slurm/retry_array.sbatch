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
NPROC=${NPROC:-8}
for k in ${OFFSETS:-1 2 3}; do
  for s in $(seq 0 $((NPROC - 1))); do
    python -m policy.eval --ckpt $CKPT --tasks $TASK --episodes ${EPISODES:-50} --seed0 1000 --only-seeds $FAILS \
      --policy-seed-offset $k --shard $s --nshards $NPROC --video 0 ${EVAL_ARGS:-} \
      --outdir $OUT/media_k$k --out $OUT/${TASK}_k${k}_shard$s.csv > $OUT/${TASK}_k${k}_shard$s.log 2>&1 &
  done
  wait
done
HAVE=$(cat $OUT/${TASK}_k*_shard*.csv 2>/dev/null | grep -c ",[01],")
echo "RETRY_DONE $TASK rows ~$HAVE (want $(( $(echo $FAILS | wc -w) * $(echo ${OFFSETS:-1 2 3} | wc -w) )))"
