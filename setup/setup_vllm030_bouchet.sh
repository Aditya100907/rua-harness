#!/bin/bash
# Second vLLM env on Bouchet, for Qwen3.8-Flash-Next (needs vLLM >= 0.30.0; docs/vlm_commander.md).
# $PROJ/envs/vllm (vLLM 0.11, Qwen3-VL-8B) is left alone. Run as a CPU job:
#
#   sbatch --export=ALL,CMD="bash setup/setup_vllm030_bouchet.sh" policy/slurm/cpu_job.sbatch
#
# vllm 0.33.0 (Nov 2 2026) pins torch 2.14.0 from PyPI; Bouchet's driver is 580.178 (CUDA 13.0), which runs
# both the CUDA 12.x and 13.0 builds. Weights are downloaded separately (policy/slurm/hf_download.sbatch). Idempotent.
set -euo pipefail
PROJ=/nfs/roberts/project/pi_dr877/ak3288
SCR=/nfs/roberts/scratch/pi_dr877/ak3288
E=${ENV_PATH:-$PROJ/envs/vllm030}
VLLM_VERSION=${VLLM_VERSION:-0.33.0}
export PIP_CACHE_DIR=$SCR/cache/pip CONDA_PKGS_DIRS=$PROJ/conda_pkgs TMPDIR=$SCR/cache/tmp
mkdir -p "$TMPDIR"
module load miniconda
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
[ -x "$E/bin/python" ] || conda create -y -q -p "$E" python=3.12
"$E/bin/python" -m pip install -q "vllm==$VLLM_VERSION" huggingface_hub
"$E/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
echo VLLM030_ENV_OK
