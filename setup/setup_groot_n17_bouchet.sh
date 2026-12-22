#!/bin/bash
# GR00T N1.7 inference environment on Bouchet (section 11 item 2, research 429 L3).
# Code: NVIDIA/Isaac-GR00T main, cloned (depth 1) to $PROJ/apollo-lab/Isaac-GR00T-n17, separate from the N1.5 clone.
# Env: $PROJ/envs/groot_n17, built with `uv sync` from the repo's own uv.lock (python 3.12, torch 2.9.0 cu128,
# transformers 4.57.3, flash-attn 2.8.3 wheel). Checkpoint: nvidia/GR00T-N1.7-LIBERO libero_10, already on disk.
# The VLM backbone nvidia/Cosmos-Reason2-2B is gated: its files come from the Hugging Face cache with Adi's token
# (HF_TOKEN_PATH, never printed or copied).
#   sbatch --partition=day --cpus-per-task=8 --mem=32G --time=2:00:00 --job-name=setup_n17 \
#     --output=$PROJ/apollo-lab/logs/setup_n17_%j.out --comment="item2 L3 | setup | ~16 SU" setup/setup_groot_n17_bouchet.sh
set -euo pipefail
PROJ=/nfs/roberts/project/pi_dr877/ak3288
SCR=/nfs/roberts/scratch/pi_dr877/ak3288
G=$PROJ/apollo-lab/Isaac-GR00T-n17
ENV=$PROJ/envs/groot_n17
export HF_HOME=$SCR/cache/hf_home HF_HUB_CACHE=$SCR/cache/hf HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export UV_CACHE_DIR=$SCR/cache/uv UV_PROJECT_ENVIRONMENT=$ENV UV_PYTHON_INSTALL_DIR=$PROJ/envs/uv_python
module load uv/0.13.5
cd $G
echo "Isaac-GR00T commit $(git rev-parse HEAD)"
uv sync --python 3.12 --frozen
$ENV/bin/python -I - <<'EOF'
import torch, transformers, flash_attn
print("torch", torch.__version__, "transformers", transformers.__version__, "flash_attn", flash_attn.__version__)
from huggingface_hub import snapshot_download
p = snapshot_download("nvidia/Cosmos-Reason2-2B", allow_patterns=["*.json", "*.txt", "*.jinja", "*.model"])
print("Cosmos-Reason2-2B config files OK")
import gr00t
from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
print("gr00t import OK")
EOF
du -sh $ENV
echo SETUP_N17_DONE
