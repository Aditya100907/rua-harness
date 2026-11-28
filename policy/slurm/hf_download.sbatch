#!/bin/bash
# Download Hugging Face models to the scratch cache (CPU node). MODELS="org/a org/b" sbatch policy/slurm/hf_download.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --job-name=hf_dl
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/hf_dl_%j.out
PROJ=/nfs/roberts/project/pi_dr877/ak3288; SCR=/nfs/roberts/scratch/pi_dr877/ak3288
export HF_HUB_CACHE=$SCR/cache/hf HF_HUB_ENABLE_HF_TRANSFER=0
for m in $MODELS; do
  echo "== $m $(date)"
  $PROJ/envs/vllm/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','*.py']))"
done
echo "HF_DL_DONE $(date)"
