#!/bin/bash
# Training with checkpoints in project space and automatic resume.
#   RUN=run1_smoke ARGS="--tasks ... --steps 20000" sbatch --partition=gpu_h200 policy/slurm/train.sbatch
#   (or: bash policy/slurm/launch_train.sh RUN "ARGS", which picks partitions by run length)
# The job stops itself before the time limit (--max-hours) and resubmits itself
# with the same RUN and ARGS until train_state.pt reaches --steps.
# Scavenge (pool S, docs/cluster_notes.md): submitted with --requeue. On preemption Slurm sends SIGTERM, train.py
# saves at the next step and exits (30 s grace), this script does not resubmit, and Slurm requeues the same job id,
# which resumes from train_state.pt. SB_EXTRA carries extra sbatch flags (--requeue) into the time-limit resubmit.
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=train
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/train_%x_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
# research D67 (Dec 3): the objective must be explicit (policy.train defaults to meanflow; the LIBERO pilot lost ~200 SU)
case " $ARGS " in *" --objective "*) ;; *) echo "refusing: ARGS has no --objective (mse or meanflow)"; exit 2;; esac
OUT=$PROJ/checkpoints/$RUN
mkdir -p $OUT
echo "$ARGS" > $OUT/args.txt
echo "job $SLURM_JOB_ID run $RUN on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) args: $ARGS"
echo "$SLURM_JOB_ID $(date +%F_%T) $SLURM_JOB_PARTITION restart=${SLURM_RESTART_COUNT:-0}" >> $OUT/jobs.txt
PREEMPTED=""; PY=""
# Requeue and preemption signal only this shell (tested Nov 29: train.py never saw SIGTERM and was killed mid-save),
# so the trap forwards TERM to train.py, which saves and exits; tee ignores TERM so the log stays open.
trap 'PREEMPTED=1; [ -n "$PY" ] && kill -TERM $PY 2>/dev/null' TERM
LIMIT_H=$(squeue -j $SLURM_JOB_ID -h -o %l | awk -F'[-:]' '{ if (NF==4) print $1*24+$2; else if (NF==3) print $1; else print 1 }')
MAXH=$(python -c "print(max(0.3, $LIMIT_H - 0.6))")
python -m policy.train $ARGS --out $OUT --resume --max-hours $MAXH --workers ${WORKERS:-5} \
  > >(trap '' TERM; exec tee $OUT/last_job.log) 2>&1 &
PY=$!
wait $PY; RC=$?
while kill -0 $PY 2>/dev/null; do wait $PY; RC=$?; done   # a trapped TERM interrupts wait: wait again for the save
sleep 1   # let tee flush
STEP=$(python -c "import torch;print(torch.load('$OUT/train_state.pt',weights_only=False)['step'])" 2>/dev/null || echo 0)
WANT=$(python -c "import sys,re;m=re.search(r'--stop-at\s+(\d+)', '''$ARGS''') or re.search(r'--steps\s+(\d+)', '''$ARGS''');print(m.group(1) if m else 20000)")
echo "finished at step $STEP of $WANT"
if [ -n "$PREEMPTED" ] || grep -q "TRAIN STOPPED at [0-9]* (signal)" $OUT/last_job.log; then
  echo "stopped by a signal (preempted, requeued or cancelled) at step $STEP: no resubmit here; Slurm requeues a --requeue job, the watcher resubmits a dead one"
  exit 0
fi
# resubmit only after a clean time-limit stop; a crash would otherwise loop forever
if [ "$RC" -ne 0 ] || ! grep -q "TRAIN STOPPED" $OUT/last_job.log; then
  [ "$STEP" -lt "$WANT" ] && echo "not resubmitting: exit code $RC or no clean stop (see $OUT/last_job.log)" && touch $OUT/CRASHED
elif [ "$STEP" -lt "$WANT" ] && [ -z "${NO_RESUBMIT:-}" ] && [ ! -f $OUT/STOP ]; then
  echo "resubmitting"
  # Dec 2 GPU rules: resubmissions stay on the gpu partition (L40S/A40) unless ALLOW_BIG_GPU=1 (Adi's yes)
  if [ "${ALLOW_BIG_GPU:-0}" != 1 ]; then PARTS=gpu; CONSTRAINT="gpu:l40s|gpu:a40"; SB_EXTRA=""; fi
  RUN=$RUN ARGS="$ARGS" WORKERS=${WORKERS:-5} PARTS=${PARTS:-} CONSTRAINT=${CONSTRAINT:-} \
    SB_EXTRA="${SB_EXTRA:-}" sbatch --job-name=$SLURM_JOB_NAME --partition=${PARTS:-$SLURM_JOB_PARTITION} ${CONSTRAINT:+--constraint=$CONSTRAINT} ${SB_EXTRA:-} \
    --time=$(squeue -j $SLURM_JOB_ID -h -o %l) $REPO/policy/slurm/train.sbatch
fi
exit 0   # a finished run is a success (the tests above end in 1 when nothing needs resubmitting)
