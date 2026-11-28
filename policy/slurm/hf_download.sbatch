#!/bin/bash
# Download Hugging Face models to the scratch cache (CPU node). MODELS="org/a org/b" sbatch policy/slurm/hf_download.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --job-name=hf_dl
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/hf_dl_%j.out
PROJ=/nfs/roberts/project/pi_dr877/ak3288; SCR=/nfs/roberts/scratch/pi_dr877/ak3288
export HF_HUB_CACHE=$SCR/cache/hf HF_HUB_ENABLE_HF_TRANSFER=0
# Few workers: 8 parallel workers were OOM-killed at 16 GB on the 186 GB Flash-Next checkpoint (Nov 28). Resumes.
W=${HF_WORKERS:-4}
ok=1
for m in $MODELS; do
  echo "== $m $(date)"
  $PROJ/envs/vllm/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$m', max_workers=$W, allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','*.py']))" || ok=0
done
[ $ok = 1 ] && echo "HF_DL_DONE $(date)" || { echo "HF_DL_FAILED $(date)"; exit 1; }
