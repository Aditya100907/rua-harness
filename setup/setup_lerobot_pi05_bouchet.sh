#!/bin/bash
# pi0.5 LIBERO (section 11 item 2, research 429 arm L2): a separate LeRobot env and the fine-tuned checkpoint.
#   sbatch --partition=day --cpus-per-task=4 --mem=32G --time=04:00:00 setup/setup_lerobot_pi05_bouchet.sh
# Env: $PROJ/envs/lerobot_pi (Python 3.12, lerobot[pi] 0.4.4). Checkpoint: lerobot/pi05_libero_finetuned_v044 (the one
# LeRobot's docs report LIBERO results for; lerobot/pi05_libero is the base model, with no normalizer stats).
# Also checks the PaliGemma tokenizer (google/paligemma-3b-pt-224) can be fetched: it is gated on Hugging Face.
#SBATCH --job-name=setup_pi05
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/setup_pi05_%j.out
set -u
PROJ=/nfs/roberts/project/pi_dr877/ak3288; SCR=/nfs/roberts/scratch/pi_dr877/ak3288
ENV=$PROJ/envs/lerobot_pi
CK=$PROJ/checkpoints/vla_libero10/lerobot_pi05_libero_finetuned_v044
export HF_HOME=$SCR/cache/hf_home HF_HUB_CACHE=$SCR/cache/hf PIP_CACHE_DIR=$SCR/cache/pip
module load miniconda
if [ ! -x $ENV/bin/python ]; then
  conda create -y -p $ENV python=3.12 || { echo SETUP_PI05_FAILED conda; exit 1; }
fi
$ENV/bin/python -m pip install -q "lerobot[pi]==0.4.4" || $ENV/bin/python -m pip install -q \
  "lerobot[pi] @ git+https://github.com/huggingface/lerobot.git@v0.4.4" || { echo SETUP_PI05_FAILED pip; exit 1; }
$ENV/bin/python -m pip freeze > $PROJ/apollo-lab/logs/lerobot_pi_freeze.txt
$ENV/bin/python - <<EOF || { echo SETUP_PI05_FAILED download; exit 1; }
from huggingface_hub import snapshot_download
print(snapshot_download("lerobot/pi05_libero_finetuned_v044", local_dir="$CK", max_workers=4))
EOF
$ENV/bin/python - <<EOF && echo TOKENIZER_OK || echo TOKENIZER_GATED_OR_FAILED
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")
print(type(t).__name__, len(t))
EOF
$ENV/bin/python -c "import lerobot, torch; print('lerobot', lerobot.__version__, 'torch', torch.__version__)"
du -sh $ENV $CK
echo SETUP_PI05_DONE
