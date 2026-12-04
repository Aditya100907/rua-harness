#!/bin/bash
# Done-check test (Adi, Dec 4; Table 3, no training): Qwen yes/no on gate-4 final frames vs the simulator.
#   NOTE=g4_oracle_home sbatch policy/slurm/done_check.sbatch
#SBATCH --job-name=donecheck
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/donecheck_%j.out
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=3:00:00
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
module load ycrc-llm >/dev/null 2>&1; echo "endpoint ${OPENAI_BASE_URL:-none}"
NOTE=${NOTE:-g4_oracle_home}
cd $REPO
python -m policy.libero.done_check --csv $REPO/results/parts/fsv2_${NOTE}_t{0,2,3}.csv \
  --epdirs $SCR/full_system_v2/${NOTE}_t{0,2,3} --out $REPO/results/parts/donecheck_${NOTE}.csv ${ARGS:-}
