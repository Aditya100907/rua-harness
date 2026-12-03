#!/bin/bash
# Failure notes (Adi, Dec 2): replay chosen (task, seed) episodes with video, one mp4 per episode.
#   ITEMS=seeds.json ([[task, seed], ...]) CKPT=... VDIR=... [POINTER=...] [PARGS=...] sbatch policy/slurm/failure_notes.sbatch
# POINTER set -> policy.eval_pointer (perceived targets), else policy.eval (oracle / sentence command).
# Small CPU job on day,scavenge; NPROC episodes in parallel.
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --job-name=fnotes
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/fnotes_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
mkdir -p $VDIR
TAG=${TAG:-$(basename $(dirname $CKPT))}
python - "$ITEMS" > $VDIR/.items.txt <<'PY'
import json, sys
for it in json.load(open(sys.argv[1]))[:int(__import__("os").environ.get("N", "100"))]:
    print(it[0], it[1])
PY
NPROC=${NPROC:-5}; i=0
while read TASK SEED; do
  if [ -n "${POINTER:-}" ]; then
    python -m policy.eval_pointer --ckpt $CKPT --pointer $POINTER --tasks $TASK --episodes 1 --seed0 $SEED \
      --out $VDIR/${TAG}_${TASK}_${SEED}.csv --video-dir $VDIR/$TAG ${PARGS:-} > $VDIR/${TAG}_${TASK}_${SEED}.log 2>&1 &
  else
    OD=$VDIR/$TAG/${TASK}_seed${SEED}
    python -m policy.eval --ckpt $CKPT --tasks $TASK --episodes 1 --seed0 $SEED --video 1 --outdir $OD \
      --out $VDIR/${TAG}_${TASK}_${SEED}.csv ${PARGS:-} > $VDIR/${TAG}_${TASK}_${SEED}.log 2>&1 &
  fi
  i=$((i+1)); [ $((i % NPROC)) = 0 ] && wait
done < $VDIR/.items.txt
wait
grep -h "" $VDIR/${TAG}_*.csv 2>/dev/null | grep -v "^task" | cut -d, -f1,3,4
