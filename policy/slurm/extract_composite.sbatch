#!/bin/bash
# CPU job array: pre-extract left, right, wrist frames for the 16 target composite tasks (one per index, sorted names).
# Training uses them as subtask segments (policy/data.py load_composite_table). Preemption-safe: DONE is written last.
#   sbatch --partition=scavenge --requeue --array=0-15 policy/slurm/extract_composite.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --job-name=extract_comp
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/extract_comp_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
T=($(ls $SCR/datasets/v1.0/target/composite/))
python -m policy.extract_frames --tasks ${T[$SLURM_ARRAY_TASK_ID]} --cams left right wrist
