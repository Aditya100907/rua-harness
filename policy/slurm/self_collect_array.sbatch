#!/bin/bash
# Self-improvement rollouts (policy/self_collect.py collect), CPU. One array element = one block of PER seeds of
# one task, NPROC simulator processes. TASKLIST "Task:blocks ..." (elements in order), seeds SEED0 + b*PER + i.
#   CKPT=.../ckpt_0020000.pt OUT=$SCR/selfimprove_raw/r1 SEED0=5000 PER=120 \
#     TASKLIST="OpenDrawer:5 TurnOnMicrowave:5 PickPlaceCounterToCabinet:8" sbatch --array=0-17 policy/slurm/self_collect_array.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --job-name=selfcollect
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/selfcollect_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
NPROC=${NPROC:-12}; PER=${PER:-120}; SEED0=${SEED0:-5000}
k=$SLURM_ARRAY_TASK_ID; TASK=""; B=0
for tb in $TASKLIST; do
  t=${tb%%:*}; n=${tb#*:}
  if [ $k -lt $n ]; then TASK=$t; B=$k; break; fi
  k=$((k-n))
done
[ -z "$TASK" ] && { echo "array index beyond TASKLIST"; exit 1; }
S0=$((SEED0 + B*PER))
LOGD=$OUT/logs/${TASK}_b$B; mkdir -p $LOGD
echo "task $TASK block $B seeds $S0..$((S0+PER-1)) ckpt $CKPT on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.self_collect collect --ckpt $CKPT --task $TASK --seed0 $S0 --episodes $PER --shard $s \
    --nshards $NPROC --out $OUT/b$B > $LOGD/shard$s.log 2>&1 &
done
wait
grep -l Traceback $LOGD/*.log && echo "SOME SHARDS FAILED"
echo "SELFCOLLECT_DONE $TASK b$B saved $(ls $OUT/b$B/$TASK/seed*.npz 2>/dev/null | wc -l)"
