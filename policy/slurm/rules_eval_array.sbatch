#!/bin/bash
# Rule-based commander, step 4: episodes, one task per array index, NPROC processes on one CPU node.
#   CKPT=$PROJ/checkpoints/fsc_points_2d/ckpt_0020000.pt TASKS="OpenDrawer TurnOnMicrowave PickPlaceCounterToCabinet" \
#     SEEDS=1000-1049 sbatch --array=0-2 policy/slurm/rules_eval_array.sbatch
# Needs `rules select` done on $DIR. Output: results/<date>_agent_plus_policy_rules_<run>_<step>_<task>.csv
#SBATCH --partition=day
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=rules_eval
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/rules_eval_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
T=($TASKS); TASK=${T[$SLURM_ARRAY_TASK_ID]}
D=${DIR:-$ROOT/runs/rules_commander/frames}
NPROC=${NPROC:-10}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
RUNID=$(basename $(dirname $CKPT)); STEP=$(basename $CKPT .pt | sed 's/ckpt_0*//')
NOTE=rules_${RUNID}_${STEP}
P=$REPO/results/parts/${NOTE}_${TASK}
mkdir -p $P; rm -f $P/shard*.csv
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.commander.rules run --dir $D --task $TASK --ckpt $CKPT --seeds $SEEDS --shard $s --nshards $NPROC \
    --out $P/shard$s.csv --epdir $ROOT/runs/rules_commander/$NOTE > $P/shard$s.log 2>&1 &
done
wait
python - <<PY
import csv, glob
rows = []
for f in sorted(glob.glob("$P/shard*.csv")):
    rows += list(csv.DictReader(open(f)))
rows.sort(key=lambda r: int(r["seed"]))
out = "$REPO/results/$(date +%F)_agent_plus_policy_${NOTE}_${TASK}.csv"
if rows:
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"RULES_DONE $TASK {sum(int(r['success']) for r in rows)}/{len(rows)} -> {out}")
PY
grep -h "Error\|Traceback" $P/shard*.log | head -5
