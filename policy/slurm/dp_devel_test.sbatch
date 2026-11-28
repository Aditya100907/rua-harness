#!/bin/bash
# Diffusion Policy end-to-end test on gpu_devel: 300 training steps at batch 64 (the real model and data,
# 3 smoke tasks, the format-study split), a resume to 400, then one scored episode per task through
# policy.eval. Reports it/s and memory so the 20k / 300k runs can be sized.
#   sbatch policy/slurm/dp_devel_test.sbatch
#SBATCH --partition=gpu_devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=dp_devel_test
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/dp_devel_test_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
OUT=$ROOT/runs/dp_devel_test
rm -rf $OUT
A="--format diffusion_policy --tasks PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave --batch 64 --save-every 200
   --cams left wrist --quantiles dataset --episodes-json $ROOT/runs/smoke_train_minus50.json --seed 0 --workers 5"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m policy.train $A --steps 300 --out $OUT --log-every 50 || exit 1
python -m policy.train $A --steps 400 --out $OUT --log-every 50 --resume || exit 1
python -m policy.eval --ckpt $OUT/ckpt_0000400.pt --tasks PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave \
  --episodes 1 --video 1 --device cuda --out $OUT/eval_test.csv --outdir $OUT/media
OMP_NUM_THREADS=2 python -m policy.eval --ckpt $OUT/ckpt_0000400.pt --tasks OpenDrawer \
  --episodes 1 --video 0 --device cpu --out $OUT/eval_test_cpu.csv
echo DP_DEVEL_TEST_DONE
