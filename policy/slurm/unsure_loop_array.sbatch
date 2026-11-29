#!/bin/bash
# Policy-led hand-off loop (policy/unsure.py loop): one (condition, task) per array index, NPROC processes on CPU.
#   NOTE=loop_sent18 CKPT=... CONDS="fixed stop home lift" TASKS="OpenDrawer ..." SIGNAL=stall40 RULES=... \
#     sbatch --array=0-11 policy/slurm/unsure_loop_array.sbatch
# Extra flags in LOOP_ARGS. For CONDS containing "agent" the job loads ycrc-llm (Flash-Next, free).
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --job-name=unsure_loop
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/unsure_loop_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
C=($CONDS); T=($TASKS)
COND=${C[$((SLURM_ARRAY_TASK_ID / ${#T[@]}))]}
TASK=${T[$((SLURM_ARRAY_TASK_ID % ${#T[@]}))]}
[ "$COND" = agent ] && { module load ycrc-llm >/dev/null 2>&1; source $REPO/policy/slurm/llm_slots.sh; }
NPROC=${NPROC:-8}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
EPISODES=${EPISODES:-50}
D=$REPO/results/parts/${NOTE}_${COND}_${TASK}
mkdir -p $D
# a repeated job resumes: unsure.py loop skips seeds already in its shard CSV
echo "cond $COND task $TASK note $NOTE ckpt $CKPT signal ${SIGNAL:-} rules ${RULES:-} on $(hostname) commit ${UNSURE_COMMIT:-}"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.unsure loop --ckpt $CKPT --condition $COND ${SIGNAL:+--signal $SIGNAL} ${RULES:+--rules $RULES} \
    --device cpu --tasks $TASK --episodes $EPISODES --shard $s --nshards $NPROC --out $D/shard$s.csv ${LOOP_ARGS:-} \
    > $D/shard$s.log 2>&1 &
done
wait
python - <<PY
import csv, glob
rows = []
for f in sorted(glob.glob("$D/shard*.csv")):
    rows += list(csv.DictReader(open(f)))
rows = list({(r["task"], r["episode"]): r for r in rows}.values())
rows.sort(key=lambda r: int(r["episode"]))
out = "$REPO/results/$(date +%F)_" + ("agent_plus_policy" if "$COND" == "agent" else "policy_only") + "_${NOTE}_${COND}_${TASK}.csv"
if rows:
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"LOOP_DONE $COND $TASK {sum(int(r['success']) for r in rows)}/{len(rows)} (expected $EPISODES) -> {out}")
PY
