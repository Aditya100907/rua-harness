#!/bin/bash
# System table (Adi, Dec 20): GR00T N1.5 as the executor on the three-step RoboCasa chains.
#   (a) agent + GR00T: policy/full_system_robocasa.py episode, the same agent (Qwen3.8-Flash-Next, ycrc-llm), scenes
#       and settings as the agent + our policy row it is paired with (ARGS, e.g. --step-end check); GR00T gets each
#       step's plain sentence (no targets).
#   (b) GR00T alone: full_system_robocasa.py alone, the whole chain instruction once, same scenes and horizon.
# One GPU for the GR00T server, one process per chain and row. Execute 16 (as T8b/T8c).
#   NOTE=gs_opt1 SEED0=2000 EPISODES=10 ARGS="--step-end check" sbatch policy/slurm/groot_system.sbatch
#SBATCH --partition=gpu
#SBATCH --constraint=gpu:l40s|gpu:a40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --job-name=groot_system
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/groot_system_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
echo "HOST $(hostname) $(nvidia-smi -L | head -1)"; date
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RUA_DRIVE_TUCK=${RUA_DRIVE_TUCK--0.10,0,-0.25} HF_HUB_OFFLINE=1
module load ycrc-llm >/dev/null 2>&1; echo "endpoint ${OPENAI_BASE_URL:-none}"
export RUA_GROOT_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
ADDR=127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))
NOTE=${NOTE:?}; CHAINS=${CHAINS:-cab fix sink}; ROWS=${ROWS:-episode alone}
SLOG=$ROOT/logs/groot_server_$SLURM_JOB_ID.log
PYTHONPATH=$ROOT/Isaac-GR00T USE_TF=0 HF_HOME=$PROJ/.cache/hf $PROJ/envs/groot/bin/python $REPO/policy/groot.py serve \
  --model-path $PROJ/checkpoints/gr00t_n15_target_only_atomic_seen --addr $ADDR > $SLOG 2>&1 &
SRV=$!
trap "kill $SRV 2>/dev/null" EXIT
for i in $(seq 120); do grep -q GROOT_SERVER_READY $SLOG && break; kill -0 $SRV 2>/dev/null || break; sleep 5; done
grep -q GROOT_SERVER_READY $SLOG || { echo "server did not start"; tail -30 $SLOG; exit 1; }
cd $REPO
# BASE=seen (research 425): the base goal comes from the pointer (perceived fixture), as our --base seen rows;
# GR00T itself still gets only the sentence (--oracle-targets keeps the pointer out of the arm's command)
BASEARGS="--base ${BASE:-oracle}"
[ "${BASE:-oracle}" = seen ] && BASEARGS="$BASEARGS --pointer ${POINTER:-$PROJ/checkpoints/pointer_v1/pointer.pt}"
P=()
for CMD in $ROWS; do
  for CH in $CHAINS; do
    python -m policy.full_system_robocasa $CMD --chain $CH $BASEARGS --episodes ${EPISODES:-10} --seed0 ${SEED0:-2000} \
      --groot $ADDR --execute 16 --oracle-targets --epdir $SCR/full_system_robocasa/${NOTE}_$CMD \
      --out $REPO/results/parts/fsv2rc_${NOTE}_${CMD}_${CH}.csv --note ${NOTE}_$CMD ${ARGS:-} \
      > $ROOT/logs/groot_system_${SLURM_JOB_ID}_${CMD}_${CH}.log 2>&1 &
    P+=($!)
  done
done
wait "${P[@]}"
date; echo GROOT_SYSTEM_DONE
