#!/bin/bash
# Navigation jobs (followups item 7), one condition per array index, NPROC shards in parallel on one CPU node.
#   CONDS="seg:replay seg:policy seg:controller_pose ctrl:pose ctrl:point" sbatch --array=0-4 policy/slurm/nav_array.sbatch
# seg:<nav>   policy/nav_segment.py on DeliverStraw demo episodes 0..EPISODES-1 (SEG_ARGS appended)
# ctrl:<pose|point>[_plan][_unstick][_s<seed0>] policy/nav_controller.py on NavigateKitchen (100 episodes, no rendering)
#SBATCH --partition=day
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --job-name=nav
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/nav_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
C=($CONDS)
COND=${C[$SLURM_ARRAY_TASK_ID]}
KIND=${COND%%:*}; ARG=${COND#*:}
NOTE=${NOTE:-nav}
D=$REPO/results/parts/${NOTE}_${COND/:/_}
mkdir -p $D
echo "cond $COND on $(hostname)"
if [ "$KIND" = ctrl ]; then
  # ARG = <pose|point>[_plan][_unstick][_s<seed0>]
  MODE=${ARG%%_*}; FL=""
  [[ $ARG == *_plan* ]] && FL="$FL --plan"
  [[ $ARG == *_unstick* ]] && FL="$FL --unstick"
  S0=$(echo $ARG | grep -o "_s[0-9]*" | tr -d _s); S0=${S0:-1000}
  python -m policy.nav_controller --mode $MODE $FL --seed0 $S0 --episodes ${CTRL_EPISODES:-100} --note nav_controller_$ARG \
    --out $REPO/results/$(date +%F)_policy_only_nav_controller_${ARG}_NavigateKitchen.csv
  exit
fi
NPROC=${NPROC:-12}
SENT=${SENT_CKPT:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.nav_segment --nav $ARG --ckpt $SENT --episodes ${EPISODES:-50} --device cpu \
    --shard $s --nshards $NPROC --out $D/shard$s.csv ${SEG_ARGS:-} > $D/shard$s.log 2>&1 &
done
wait
python - <<PY
import csv, glob
rows = []
for f in sorted(glob.glob("$D/shard*.csv")):
    rows += list(csv.DictReader(open(f)))
rows.sort(key=lambda r: int(r["episode"]))
out = "$REPO/results/$(date +%F)_policy_only_${NOTE}_segment_${ARG}_DeliverStraw.csv"
if rows:
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"NAVSEG_DONE $COND reached {sum(int(r['reached']) for r in rows)}/{len(rows)} "
      f"success {sum(int(r['success']) for r in rows)}/{len(rows)} -> {out}")
PY
