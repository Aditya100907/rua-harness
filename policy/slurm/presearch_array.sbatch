#!/bin/bash
# Pre-call search (policy/presearch.py), policy + 2 ensemble members on CPU: one cell per array index.
#   CELLS="all_new:plain:min:OpenDrawer all_new:base:min:OpenDrawer ..." sbatch --array=0-N policy/slurm/presearch_array.sbatch
# A cell is scenes:mode:pick:task (scenes = a RUA_SCENES preset). Env: EPISODES (50), SEED0 (1000), NPROC (12), NOTE.
# Output: results/parts/presearch_<NOTE>/<scenes>_<mode>_<pick>_<task>_shard*.csv
#SBATCH --partition=day
#SBATCH --cpus-per-task=24
#SBATCH --mem=150G
#SBATCH --time=10:00:00
#SBATCH --job-name=presearch
#SBATCH --requeue
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/presearch_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
C=($CELLS)
CELL=${C[$SLURM_ARRAY_TASK_ID]}
IFS=: read SCN MODE PICK TASK <<< "$CELL"
EPISODES=${EPISODES:-50}; SEED0=${SEED0:-1000}; NPROC=${NPROC:-12}; NOTE=${NOTE:-sentence_all18_300k}
CK=$PROJ/checkpoints/fs_mse_sentence_all18
CKPT=$CK/ckpt_0300000.pt
ENS="${CK}_seed1/ckpt_0300000.pt ${CK}_seed2/ckpt_0300000.pt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
if [ "$SCN" != "target" ]; then export RUA_SCENES=$SCN; else unset RUA_SCENES; fi
D=$REPO/results/parts/presearch_$NOTE
mkdir -p $D
B=$D/${SCN}_${MODE}_${PICK}_${TASK}
rm -f ${B}_shard*.csv
echo "cell $CELL seeds $SEED0+$EPISODES nproc $NPROC on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.presearch --ckpt $CKPT --ens $ENS --mode $MODE --pick $PICK --tasks $TASK --episodes $EPISODES \
    --seed0 $SEED0 --shard $s --nshards $NPROC --device cpu --out ${B}_shard$s.csv > ${B}_shard$s.log 2>&1 &
done
wait
n=$(cat ${B}_shard*.csv 2>/dev/null | grep -vc '^task,')
echo "PRESEARCH_DONE $CELL rows $n of $EPISODES"
grep -h "Error\|Traceback" ${B}_shard*.log | head -5
