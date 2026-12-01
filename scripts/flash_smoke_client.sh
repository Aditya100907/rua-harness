#!/bin/bash
# Client half of the Qwen3.8-Flash-Next smoke test, run inside the server job:
#   CLIENT_CMD="bash $REPO/scripts/flash_smoke_client.sh" sbatch --time=01:00:00 policy/slurm/vlm_server_flash.sbatch
# 1. scripts/vlm_smoke.py (tool call, structured output, decode speed); 2. ONE commander episode (OpenDrawer).
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
cd $REPO
J=${SLURM_JOB_ID:-local}
python scripts/vlm_smoke.py --url "$URL" --out $ROOT/runs/vlm_smoke_flash_$J.json
CKPT=${CKPT:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 timeout 1500 python -m policy.commander.open_model --ckpt $CKPT --tasks OpenDrawer \
    --episodes 1 --url "$URL" --model-id Qwen/Qwen3.8-Flash-Next-FP8 --note flash_smoke_$J \
    --out $ROOT/runs/vlm_commander/flash_smoke_$J.csv
