#!/bin/bash
# Rule-based commander, step 2: SAM 3 on every saved frame, then stop (holds the GPU only for the batch).
# Starts HexaShell's sam3_server.py on localhost inside this job (no forwarder, no address file), runs
# `rules segment`, exits. Run after rules_frames.sbatch. Counts as 1 GPU toward the project's 8.
#   sbatch -p gpu_devel --dependency=afterok:<frames job> policy/slurm/rules_sam3.sbatch
#SBATCH --partition=gpu_devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=rules_sam3
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/rules_sam3_%j.out
set -euo pipefail
PROJ=/nfs/roberts/project/pi_dr877/ak3288
SCR=/nfs/roberts/scratch/pi_dr877/ak3288
PY=$PROJ/envs/sam3/bin/python
D=${DIR:-$PROJ/apollo-lab/runs/rules_commander/frames}
PORT=${PORT:-18298}
export HF_HUB_CACHE=$SCR/cache/hf HF_HUB_OFFLINE=1 PYTHONPATH=$PROJ/apollo-lab/rua-harness PYTHONUNBUFFERED=1
LOG=$PROJ/apollo-lab/logs/rules_sam3_server_${SLURM_JOB_ID}.log
"$PY" $PROJ/apollo-lab/HexaShell/services/sam3_server.py --port $PORT --checkpoint $SCR/models/sam3/sam3.pt > $LOG 2>&1 &
SERVER=$!
trap "kill $SERVER 2>/dev/null || true" EXIT
for i in $(seq 1 600); do
  curl -sf --max-time 5 http://127.0.0.1:$PORT/health > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "server exited"; tail -30 $LOG; exit 1; }
  sleep 1
done
echo "server up after $i s"
cd $PROJ/apollo-lab/runs
"$PY" -m policy.commander.rules segment --dir $D --url http://127.0.0.1:$PORT
echo "SAM3_DONE $(ls $D/*_masks.json | wc -l) frames"
