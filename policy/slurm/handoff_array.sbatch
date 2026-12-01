#!/bin/bash
# Hand-off test (policy/handoff.py): one task per array index, NPROC simulator processes on a CPU node.
#   CKPT=... TASKS="OpenDrawer ..." SCENES=runs/smoke_heldout50.json CONDS="start mid50 pert50" EPISODES=50 \
#     NOTE=handoff_x sbatch --array=0-2 policy/slurm/handoff_array.sbatch
# CKPT=replay plays the demos' own actions from the restore point (replay test for mid-task restores).
#SBATCH --partition=day
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --job-name=handoff
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/handoff_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
T=($TASKS)
TASK=${T[$SLURM_ARRAY_TASK_ID]}
SUB=""
if [ -n "${SPLIT_CONDS:-}" ]; then   # one array index per (task, condition): --array=0-$((ntasks*nconds-1))
  CC=($CONDS); NC=${#CC[@]}
  TASK=${T[$((SLURM_ARRAY_TASK_ID / NC))]}; CONDS=${CC[$((SLURM_ARRAY_TASK_ID % NC))]}; SUB="_$CONDS"
fi
NPROC=${NPROC:-12}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 HF_HUB_OFFLINE=1
# scavenge can place a CPU job on a GPU node, where hardware EGL fails without a GPU allocation:
# use mesa's software EGL device there (as policy/slurm/pointer_eval_array.sbatch)
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
EPISODES=${EPISODES:-50}
if [ "$CKPT" = replay ]; then CK="--replay"; else CK="--ckpt $CKPT"; fi
D=$REPO/results/parts/handoff_${NOTE}_${TASK}${SUB}   # own prefix: eval_array.sbatch uses parts/<NOTE>_<TASK> and clears it
mkdir -p $D
[ -n "${RESUME:-}" ] || rm -f $D/shard*.csv     # RESUME=1: keep shard CSVs, finish missing episodes
echo "task $TASK note $NOTE ckpt $CKPT conds $CONDS on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.handoff $CK --tasks $TASK --demo-scenes $SCENES --conditions $CONDS --episodes $EPISODES \
    --shard $s --nshards $NPROC --device cpu --out $D/shard$s.csv ${HANDOFF_ARGS:-} > $D/shard$s.log 2>&1 &
done
wait
# retry pass: a shard that crashed (e.g. oneDNN "could not create a primitive" under memory pressure) runs again
# alone; handoff.py skips the episodes already in its CSV
for s in $(seq 0 $((NPROC-1))); do
  if grep -q Traceback $D/shard$s.log; then
    echo "retrying shard $s"; mv $D/shard$s.log $D/shard$s.failed$(date +%s).log
    python -m policy.handoff $CK --tasks $TASK --demo-scenes $SCENES --conditions $CONDS --episodes $EPISODES \
      --shard $s --nshards $NPROC --device cpu --out $D/shard$s.csv ${HANDOFF_ARGS:-} > $D/shard$s.log 2>&1
  fi
done
python - <<PY
import csv, glob
rows = []
for f in sorted(glob.glob("$D/shard*.csv")):
    rows += list(csv.DictReader(open(f)))
rows.sort(key=lambda r: (r["condition"], int(r["episode"])))
out = "$REPO/results/$(date +%F)_handoff_${NOTE}_${TASK}${SUB}.csv"
if not rows:
    print("HANDOFF_EMPTY $TASK: no rows (see $D/shard*.log)")
if rows:
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
n, ok = Counter(r["condition"] for r in rows), Counter(r["condition"] for r in rows if r["success"] == "1")
print("HANDOFF_DONE $TASK", {c: f"{ok[c]}/{n[c]}" for c in n}, "->", out)
PY
