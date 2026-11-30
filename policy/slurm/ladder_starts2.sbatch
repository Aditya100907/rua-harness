#!/bin/bash
# TABLE: multi-step table (chains). Fixture offsets from the demos' saved initial states, per side word
# (policy/ladder_home.py starts2), for the oracle and seen seam modes. NSH shards per task, CPU.
# Writes runs/ladder_starts2/part_<Task>_<shard>.json (+ .log with one line per demo) and
# policy/ladder_starts_v2.json in the cluster checkout (copy it back to the Mac and commit).
# Never writes policy/ladder_starts.json (v1 record).
#SBATCH --partition=day
#SBATCH --cpus-per-task=32
#SBATCH --mem=150G
#SBATCH --time=6:00:00
#SBATCH --job-name=starts2
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/starts2_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=$ROOT/runs/ladder_starts2; mkdir -p $D
TASKS=${TASKS:-"OpenCabinet OpenDrawer TurnOnSinkFaucet PickPlaceCounterToCabinet PickPlaceSinkToCounter"}
NSH=${NSH:-6}
for t in $TASKS; do
  for s in $(seq 0 $((NSH-1))); do
    python -m policy.ladder_home starts2 --tasks $t --demos ${DEMOS:-150} --resets ${RESETS:-20} \
      --shard $s --nshards $NSH --out $D/part_${t}_$s.json > $D/part_${t}_$s.log 2>&1 &
  done
done
wait
python -m policy.ladder_home merge $D/part_*_*.json --out $REPO/policy/ladder_starts_v2.json
echo STARTS2_DONE
