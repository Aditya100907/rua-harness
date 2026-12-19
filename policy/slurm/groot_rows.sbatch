#!/bin/bash
# T8: GR00T N1.5 target_only in our own evaluation (policy/groot.py), same seeds as our policies.
# TASKS, EPISODES, NPROC, NOTE, EVAL_ARGS. One GPU: the GR00T server plus NPROC simulators. Rows resume.
#SBATCH --partition=gpu
#SBATCH --constraint=gpu:l40s|gpu:a40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --job-name=groot_rows
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/groot_rows_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
echo "HOST $(hostname) $(nvidia-smi -L | head -1)"; date
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RUA_GROOT_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
ADDR=127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))
NPROC=${NPROC:-8}; EPISODES=${EPISODES:-50}; NOTE=${NOTE:?}; TASKS=${TASKS:-$ALL_TASKS}
SLOG=$ROOT/logs/groot_server_$SLURM_JOB_ID.log
PYTHONPATH=$ROOT/Isaac-GR00T USE_TF=0 HF_HOME=$PROJ/.cache/hf $PROJ/envs/groot/bin/python $REPO/policy/groot.py serve \
  --model-path $PROJ/checkpoints/gr00t_n15_target_only_atomic_seen --addr $ADDR > $SLOG 2>&1 &
SRV=$!
trap "kill $SRV 2>/dev/null" EXIT
for i in $(seq 120); do grep -q GROOT_SERVER_READY $SLOG && break; kill -0 $SRV 2>/dev/null || break; sleep 5; done
grep -q GROOT_SERVER_READY $SLOG || { echo "server did not start"; tail -30 $SLOG; exit 1; }
for TASK in $TASKS; do
  D=$REPO/results/parts/${NOTE}_${TASK}; mkdir -p $D
  for pass in 1 2; do            # pass 2 fills rows of a shard that crashed (eval.py skips seeds already written)
    have=$(cat $D/shard*.csv 2>/dev/null | grep -c "^$TASK,")
    [ "$have" -ge "$EPISODES" ] && break
    P=()
    for s in $(seq 0 $((NPROC-1))); do
      python -m policy.eval --groot $ADDR --execute 16 --tasks $TASK --episodes $EPISODES --shard $s --nshards $NPROC \
        --video 2 --out $D/shard$s.csv --outdir $ROOT/runs/eval_media/${NOTE} ${EVAL_ARGS:-} >> $D/shard$s.log 2>&1 &
      P+=($!)
    done
    wait "${P[@]}"
  done
  python - <<PY
import csv, glob
rows = [r for f in sorted(glob.glob("$D/shard*.csv")) for r in csv.DictReader(open(f))]
rows = sorted({r["episode"]: r for r in rows}.values(), key=lambda r: int(r["episode"]))
if rows:
    w = csv.DictWriter(open("$REPO/results/$(date +%F)_policy_only_${NOTE}_${TASK}.csv", "w", newline=""), fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"EVAL_DONE $TASK {sum(int(r['success']) for r in rows)}/{len(rows)} (expected $EPISODES)", flush=True)
PY
done
date; echo GROOT_ROWS_DONE
