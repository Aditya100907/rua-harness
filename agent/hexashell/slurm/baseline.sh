#!/bin/bash
# Sequential HexaShell agent-only baseline: 3 tasks, seeds 1000-1009, one episode at a time.
# Submit from a Bouchet login node:  sbatch /home/wpg7/HexaShell/slurm/baseline.sh
# Do not set HEXASHELL_RUN_SKILL. Do not apply patches/run_skill_stub.patch before this job finishes.
#SBATCH --partition=gpu
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --job-name=hexashell_baseline
#SBATCH --output=/home/wpg7/HexaShell/results/baseline_%j.log

set -uo pipefail
cd /home/wpg7/HexaShell
module reset
module load ycrc-llm
# shellcheck disable=SC1091
source config/env.sh

export HEXASHELL_API_BASE="${OPENAI_BASE_URL:?module load ycrc-llm did not set OPENAI_BASE_URL}"
export HEXASHELL_MODEL="Qwen3.8-Flash-Next"
export HEXASHELL_ROBOCASA_SPLIT=pretrain
unset HEXASHELL_RUN_SKILL

key="$HOME/.config/hexashell/api-key"
if [ -e "$key" ]; then
    mv "$key" "$key.bak.$(date +%s)"
    echo "moved $key aside so the key from ycrc-llm is the one HexaShell reads"
fi

mkdir -p results/baseline logs
sha="$(git rev-parse --short HEAD)"
git diff --quiet || sha="${sha}-dirty"
printf '%s\n' "$sha" > results/baseline/code_commit.txt

echo "=== $(date '+%F %T') host=$(hostname) job=${SLURM_JOB_ID:-local}"
echo "model=$HEXASHELL_MODEL api_base=$HEXASHELL_API_BASE split=pretrain commit=$sha seeds=1000-1009"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# One GPU is visible inside the allocation. sam3_service.sh and --egl both want that index.
GPU="$(nvidia-smi --query-gpu=index --format=csv,noheader | head -n 1 | tr -d ' ')"
echo "gpu_index=$GPU"

cleanup() { bash scripts/sam3_service.sh stop 18300 || true; }
trap cleanup EXIT
bash scripts/sam3_service.sh start "$GPU" 18300
bash scripts/sam3_service.sh status 18300

run_one() {
    local task=$1 seed=$2
    if compgen -G "results/baseline/${task}_s${seed}-*/result.json" > /dev/null; then
        echo "=== $(date '+%F %T') skip $task seed $seed"
        return 0
    fi
    echo "=== $(date '+%F %T') start $task seed $seed"
    if "$HEXASHELL_PYTHON" -m hexashell.benches.run \
        --bench robocasa \
        --task "$task" \
        --seed "$seed" \
        --split pretrain \
        --egl "$GPU" \
        --out results/baseline
    then
        echo "=== $(date '+%F %T') done $task seed $seed"
    else
        echo "=== $(date '+%F %T') FAILED $task seed $seed (continuing)"
    fi
}

for task in OpenDrawer PickPlaceCounterToCabinet TurnOnMicrowave; do
    for seed in $(seq 1000 1009); do
        run_one "$task" "$seed"
    done
done

"$HEXASHELL_PYTHON" scripts/records_to_csv.py \
    --records results/baseline \
    --out results/2026-11-27_agent_only_pretrain_n10.csv \
    --commit-file results/baseline/code_commit.txt
echo "=== $(date '+%F %T') baseline finished"
