#!/bin/bash
# TABLE: multi-step table (chains). Fixture offsets from the demos' saved initial states, per side word
# (policy/ladder_home.py starts2), for the oracle and seen seam modes. One array index per task, NSH shards.
#   J=$(sbatch --parsable --array=0-4 policy/slurm/ladder_starts2.sbatch)
#   sbatch --dependency=afterok:$J --export=ALL,MERGE=1 policy/slurm/ladder_starts2.sbatch
# Writes runs/ladder_starts2/part_<Task>_<shard>.json (+ .log, one line per demo); MERGE=1 writes
# policy/ladder_starts_v2.json in the cluster checkout (copy it back to the Mac and commit).
# Never writes policy/ladder_starts.json (v1 record).
#SBATCH --partition=day
#SBATCH --cpus-per-task=7
#SBATCH --mem=40G
#SBATCH --time=6:00:00
#SBATCH --job-name=starts2
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/starts2_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=$ROOT/runs/ladder_starts2; mkdir -p $D
if [ -n "$MERGE" ]; then
  python -m policy.ladder_home merge $D/part_*_*.json --out $REPO/policy/ladder_starts_v2.json
  echo STARTS2_MERGED; exit 0
fi
T=(OpenCabinet OpenDrawer TurnOnSinkFaucet PickPlaceCounterToCabinet PickPlaceSinkToCounter)
t=${T[$SLURM_ARRAY_TASK_ID]}
NSH=${NSH:-6}
for s in $(seq 0 $((NSH-1))); do
  python -m policy.ladder_home starts2 --tasks $t --demos ${DEMOS:-150} --resets ${RESETS:-20} \
    --shard $s --nshards $NSH --out $D/part_${t}_$s.json > $D/part_${t}_$s.log 2>&1 &
done
wait
echo STARTS2_DONE $t
