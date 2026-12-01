#!/bin/bash
# CPU job array: training keep-masks (policy/mask_render.py) for the masked fine-tune (test 3, docs/research_journal.md, test 3).
# One index = one chunk of CHUNK demos of one task; demos 0..MAXEP-1. 18 tasks x (MAXEP/CHUNK) chunks.
#   MAXEP=250 CHUNK=25 sbatch --array=0-179%90 policy/slurm/mask_render_array.sbatch
# Output $SCR/masks/<task>/episode_NNNNNN.npz (+ snaps/ for chunk starts). Done episodes are skipped (resume).
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=03:00:00
#SBATCH --job-name=mask_render
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/mask_render_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export LP_NUM_THREADS=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CHUNK=${CHUNK:-25}; MAXEP=${MAXEP:-250}; NCHUNK=$(( (MAXEP + CHUNK - 1) / CHUNK ))
T=(${TASKS:-$ALL_TASKS})
i=$SLURM_ARRAY_TASK_ID
TASK=${T[$((i / NCHUNK))]}
C=$((i % NCHUNK))
if [ -z "$TASK" ]; then echo "index $i: no task"; exit 0; fi
echo "index $i task $TASK chunk $C on $(hostname)"
python -m policy.mask_render --task $TASK --chunk $C --chunk-size $CHUNK --max-episode $MAXEP --cams left wrist \
  --out ${MASK_OUT:-$SCR/masks}
