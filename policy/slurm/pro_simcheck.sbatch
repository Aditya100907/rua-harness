#!/bin/bash
# LIBERO-PRO sim check (policy/libero/pro_simcheck.py; Adi Dec 4 matched row, Table 3, no training, ~1 SU).
# Same 3 swap tasks x seeds 0-9 in liberopro (bench-libero venv, robosuite 1.5.2) and in our LIBERO
# (robosuite 1.4.1); compares body positions, images and a fixed-action hand path.
#SBATCH --job-name=prosim
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/prosim_%j.out
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/libero_common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=${OUT:-$SCR/pro_simcheck}
# PSARGS: extra pro_simcheck flags, e.g. "--task-ids 0 1 2 --nseeds 11" (default: the 3 swap suites, t0, seeds 0-9)
cd $REPO
if [ "${MODE:-}" = "targets" ]; then  # oracle targets, base vs swap scene
  python -m policy.libero.pro_simcheck targets --out $OUT ${PSARGS:-}
  exit
fi
if [ "${MODE:-}" = "extra" ]; then    # after a full run: seed-order check and our eval's pro_reset vs the dump
  echo "== pro side, seeds in reverse order"
  ( source $PROJ/libero-pro/env.sh; unset CUDA_VISIBLE_DEVICES; $LIBERO_BENCH_PY -I policy/libero/pro_simcheck.py pro_rev --out $OUT ${PSARGS:-} ) || exit 1
  python -m policy.libero.pro_simcheck compare_rev --out $OUT ${PSARGS:-}
  echo "== our eval pro_reset vs the pro dump"
  python -m policy.libero.pro_simcheck check_eval --out $OUT ${PSARGS:-}
  exit
fi
echo "== pro side"
( source $PROJ/libero-pro/env.sh; unset CUDA_VISIBLE_DEVICES; $LIBERO_BENCH_PY -I policy/libero/pro_simcheck.py pro --out $OUT ${PSARGS:-} ) || exit 1
echo "== ours side"
python -m policy.libero.pro_simcheck ours --out $OUT ${PSARGS:-} || exit 1
echo "== compare"
python -m policy.libero.pro_simcheck compare --out $OUT ${PSARGS:-}
