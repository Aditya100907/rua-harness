#!/bin/bash
# Two-step chain with an unseen object (policy/heldout_chain.py), CPU. One array index per condition in CONDS
# (";"-separated "tag:heldout_chain flags"). Default: held-out val gated, name dropped, drawer alone, seen gated.
#   CKPT=$PROJ/checkpoints/gen_v2_points_2d_nd30/ckpt_0020000.pt sbatch --array=0-3 policy/slurm/heldout_chain_array.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --job-name=hochain
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/hochain_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
if nvidia-smi -L > /dev/null 2>&1; then     # scavenge CPU job on a GPU node: software EGL (as pointer_eval_array)
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
CONDS=${CONDS:-"val:--scenes val;valnoname:--scenes val --drop name;valdrawer:--scenes val --mode alone2;seen:--scenes seen --episodes 50"}
IFS=';' read -ra C <<< "$CONDS"
COND=${C[$SLURM_ARRAY_TASK_ID]}; TAG=${COND%%:*}; FLAGS=${COND#*:}
NPROC=${NPROC:-12}
RUNID=$(basename $(dirname $CKPT)); STEP=$(basename $CKPT .pt | sed 's/ckpt_0*//')
NOTE=${RUNID}_${STEP}_chain_${TAG}
D=$REPO/results/parts/$NOTE
mkdir -p $D; rm -f $D/shard*.csv
echo "cond $TAG flags $FLAGS ckpt $CKPT on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.heldout_chain --ckpt $CKPT $FLAGS --shard $s --nshards $NPROC --note $NOTE \
    --out $D/shard$s.csv > $D/shard$s.log 2>&1 &
done
wait
OUT=$REPO/results/$(date +%F)_policy_only_${NOTE}.csv
python - "$D" "$OUT" <<'PY'
import csv, glob, sys
rows = []
for p in sorted(glob.glob(sys.argv[1] + "/shard*.csv")):
    rows += list(csv.DictReader(open(p)))
rows.sort(key=lambda r: int(r["episode"]))
if rows:
    w = csv.DictWriter(open(sys.argv[2], "w", newline=""), fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
v = [r for r in rows if r["valid"] == "1"]
s1 = sum(r["step_success"].startswith("1") for r in v)
print(f"CHAIN_DONE {len(rows)} rows, {len(v)} valid, chain success {sum(int(r['success']) for r in v)}, "
      f"step 1 passed {s1} -> {sys.argv[2]}")
PY
grep -l Traceback $D/shard*.log && tail -20 $(grep -l Traceback $D/shard*.log | head -1)
