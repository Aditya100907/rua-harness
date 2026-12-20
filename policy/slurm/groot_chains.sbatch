#!/bin/bash
# T8c: GR00T N1.5 target_only on the three-step chains (policy/ladder.py --groot), the paper's seam rule
# (gated_home_base_oracle2, ladder_starts_v2.json, tuck -0.10,0,-0.25), seeds 2000-2394, sentence per step,
# execute 16. One GPU for the GR00T server plus NPROC chain shards. Rows resume (ladder.py skips written seeds).
#   NOTE=groot_n15_chains CHAINS="cab fix sink" NPROC=14 sbatch policy/slurm/groot_chains.sbatch
#SBATCH --partition=gpu
#SBATCH --constraint=gpu:l40s|gpu:a40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:55:00
#SBATCH --job-name=groot_chains
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/groot_chains_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
echo "HOST $(hostname) $(nvidia-smi -L | head -1)"; date
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RUA_DRIVE_TUCK=-0.10,0,-0.25
export RUA_GROOT_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
ADDR=127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))
NPROC=${NPROC:-14}; NOTE=${NOTE:?}; CHAINS=${CHAINS:-cab fix sink}
SLOG=$ROOT/logs/groot_server_$SLURM_JOB_ID.log
PYTHONPATH=$ROOT/Isaac-GR00T USE_TF=0 HF_HOME=$PROJ/.cache/hf $PROJ/envs/groot/bin/python $REPO/policy/groot.py serve \
  --model-path $PROJ/checkpoints/gr00t_n15_target_only_atomic_seen --addr $ADDR > $SLOG 2>&1 &
SRV=$!
trap "kill $SRV 2>/dev/null" EXIT
for i in $(seq 120); do grep -q GROOT_SERVER_READY $SLOG && break; kill -0 $SRV 2>/dev/null || break; sleep 5; done
grep -q GROOT_SERVER_READY $SLOG || { echo "server did not start"; tail -30 $SLOG; exit 1; }
D=$REPO/results/parts/ladder_$NOTE; mkdir -p $D
P=(); k=0; N=$(echo $CHAINS | wc -w)
for CH in $CHAINS; do                       # NPROC shards split over the chains
  ns=$(( NPROC / N ))
  for s in $(seq 0 $((ns - 1))); do
    python -m policy.ladder --groot $ADDR --execute 16 --chain $CH --mode gated_home_base_oracle2 --seed0 2000 \
      --episodes 395 --starts-file $REPO/policy/ladder_starts_v2.json --shard $s --nshards $ns --device cpu \
      --note $NOTE ${LADDER_ARGS:-} --out $D/${CH}_shard$s.csv > $D/${CH}_shard$s.log 2>&1 &
    P+=($!)
  done
done
wait "${P[@]}"
for CH in $CHAINS; do
  python -c "import csv,glob; r=[x for f in glob.glob('$D/${CH}_shard*.csv') for x in csv.DictReader(open(f)) if x['valid']=='1']; print('CHAIN_DONE $CH', sum(int(x['success']) for x in r), '/', len(r))"
done
date; echo GROOT_CHAINS_DONE
