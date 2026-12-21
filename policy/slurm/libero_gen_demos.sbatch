#!/bin/bash
# R1 LIBERO demo generator smoke (policy/libero/gen_demos.py): one task per array index. Generate ATTEMPTS layouts,
# then replay the kept demos in a fresh env (target >= 9/10). Data only, no training. CPU, 2 cores, 16 GB.
# Cost: bills 2 SU/h on day (0.2 on scavenge); ~30 min per task -> ~3 SU for 3 tasks, cap 3 x 4 h x 2 = 24 SU.
#   TASKS="libero_spatial/0 libero_object/0 libero_goal/put_the_bowl_on_the_plate" OUT=$SCR/libero_gen/smoke \
#     [ATTEMPTS=20] [EVAL_LAYOUTS=path.json] [KEPT_TARGET=N] [GUARD_SOURCES=all|swap] sbatch --array=0-2 policy/slurm/libero_gen_demos.sbatch
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=libero_gen
#SBATCH --comment="R1 generator smoke | data | ~3 SU"
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/libero_gen_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
cd /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness
T=($TASKS)
TASK=${T[$SLURM_ARRAY_TASK_ID]}
OUT=${OUT:?set OUT}
echo "R1 generator smoke | data | ~3 SU | task $TASK out $OUT host $(hostname) commit $(git rev-parse --short HEAD 2>/dev/null)"
python -u -m policy.libero.gen_demos generate --tasks $TASK --attempts ${ATTEMPTS:-20} --out $OUT \
  ${EVAL_LAYOUTS:+--eval-layouts $EVAL_LAYOUTS} ${KEPT_TARGET:+--kept-target $KEPT_TARGET} \
  ${GUARD_SOURCES:+--guard-sources $GUARD_SOURCES} || exit 1
python -u -m policy.libero.gen_demos replay --dir $OUT --tasks $(python -c "
from policy.libero.gen_demos import resolve; print(resolve('$TASK')['key'])") --n 10
echo LIBERO_GEN_DONE $TASK
