#!/bin/bash
# Policy-led hand-off signals (policy/unsure.py log): one task per array index, NPROC processes on CPU.
#   NOTE=unsure_sent18 CKPT=... MEMBERS="CK1 CK2" SAMPLES=0 TASKS="OpenDrawer ..." EPISODES=50 \
#     sbatch --array=0-2 policy/slurm/unsure_array.sbatch
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --job-name=unsure
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/unsure_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
# scavenge can place a CPU job on a GPU node, where hardware EGL fails without a GPU allocation: use mesa's
# software EGL device there (as pointer_eval_array.sbatch)
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
T=($TASKS)
TASK=${T[$SLURM_ARRAY_TASK_ID]}
NPROC=${NPROC:-12}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
EPISODES=${EPISODES:-50}
D=$REPO/results/parts/${NOTE}_${TASK}
SIG=$ROOT/runs/unsure/${NOTE}
mkdir -p $D $SIG
# a requeued or repeated job resumes: unsure.py skips episodes already in $SIG (shard CSVs are appended, merge dedupes)
echo "task $TASK note $NOTE ckpt $CKPT members ${MEMBERS:-} samples ${SAMPLES:-0} on $(hostname) commit ${UNSURE_COMMIT:-$(cat $REPO/COMMIT 2>/dev/null)}"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.unsure log --ckpt $CKPT ${MEMBERS:+--members $MEMBERS} --samples ${SAMPLES:-0} --device cpu \
    --tasks $TASK --episodes $EPISODES --shard $s --nshards $NPROC --out $D/shard$s.csv --outdir $SIG \
    > $D/shard$s.log 2>&1 &
done
wait
python - <<PY
import csv, glob
rows = []
for f in sorted(glob.glob("$D/shard*.csv")):
    rows += list(csv.DictReader(open(f)))
rows = list({(r["task"], r["episode"]): r for r in rows}.values())     # dedupe
rows.sort(key=lambda r: int(r["episode"]))
out = "$REPO/results/$(date +%F)_policy_only_${NOTE}_${TASK}.csv"
if rows:
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"UNSURE_DONE $TASK {sum(int(r['success']) for r in rows)}/{len(rows)} (expected $EPISODES) -> {out}")
PY
