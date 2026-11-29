#!/bin/bash
# Qwen3.8-Flash-Next (official FP8 checkpoint) served by vLLM >= 0.30 on 2 x H200, tensor + expert parallel
# (the FP8 checkpoint's 128-wide weight blocks do not split under plain TP). Main commander model
# (docs/STANDING_ORDERS.md, "Commander model"; docs/vlm_commander.md, "Qwen3.8-Flash-Next").
#
#   sbatch --time=01:00:00 policy/slurm/vlm_server_flash.sbatch     # smoke test; size --time to the batch
#
# Writes runs/vlm_server_flash.txt once healthy; served model name "vlm", like vlm_server.sbatch, so
# policy/commander/open_model.py needs only --url (or the address file) and --model-id for the CSV.
# Thinking is off by default for every request (--default-chat-template-kwargs); a client can turn it on
# per request with chat_template_kwargs {"enable_thinking": true}. Reasoning text, if any, is split out of
# message.content by --reasoning-parser qwen3. Tool calls: --tool-call-parser qwen3_coder (for HexaShell).
# Same idle guard as vlm_server.sbatch (YCRC cancels GPU jobs idle 1 hour).
#SBATCH --partition=gpu_h200
#SBATCH --gpus=2
#SBATCH --cpus-per-task=12
#SBATCH --mem=320G
#SBATCH --time=01:00:00
#SBATCH --job-name=vlm_flash
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/vlm_flash_%j.out
export ENV=${ENV:-/nfs/roberts/project/pi_dr877/ak3288/envs/vllm030}
# FlashInfer JIT-compiles its all-reduce fusion kernel at start-up and needs nvcc: use the CUDA 13 toolkit that
# ships in the env's pip packages (matches torch cu130). Without it: "Could not find nvcc" (job 34975270, Nov 28).
export CUDA_HOME=$ENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
# FlashInfer all-reduce JIT-compiles a kernel whose CCCL headers do not match the pip CUDA 13 nvcc (jobs 34977520,
# 35045048); the pass_config flag does not turn it off in vLLM 0.33. Use vLLM's standard all-reduce instead.
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export FLASHINFER_WORKSPACE_BASE=/nfs/roberts/scratch/pi_dr877/ak3288/cache/flashinfer
export MODEL=${MODEL:-Qwen/Qwen3.8-Flash-Next-FP8}
export TP=${TP:-2}
export TAG=${TAG:-flash}
export PORT=${PORT:-18410}
export MAXLEN=${MAXLEN:-32768}
export MM_LIMIT=${MM_LIMIT:-'{"image": 12}'}
export GPU_UTIL=${GPU_UTIL:-0.92}
export LOAD_WAIT_S=${LOAD_WAIT_S:-3000}   # 186 GB from NFS scratch plus compile and CUDA graphs
export IDLE_MIN=${IDLE_MIN:-20}
export START_GRACE_MIN=${START_GRACE_MIN:-30}
# EXTRA is split on spaces, so the JSON values below have none.
MTP=${MTP:-3}   # MTP speculative tokens (0 = off)
SPEC=""; [ "$MTP" -gt 0 ] && SPEC="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}"
THINK=${THINK:-false}
export EXTRA="--enable-expert-parallel --moe-backend triton --max-num-seqs 256 --enable-prefix-caching \
--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
--reasoning-parser qwen3 --default-chat-template-kwargs {\"enable_thinking\":$THINK} $SPEC ${EXTRA_MORE:-}"
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/vlm_server.sbatch
