#!/bin/bash
# System table cost (Adi, Dec 20): ours (3D, sentence, pointer) and GR00T N1.5, same GPU node, one job.
#SBATCH --partition=gpu
#SBATCH --constraint=gpu:a40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=latency_bench
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/latency_bench_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
echo "HOST $(hostname) $(nvidia-smi -L | head -1)"
export HF_HUB_OFFLINE=1
O=$ROOT/runs/latency_bench/$SLURM_JOB_ID; mkdir -p $O; cd $REPO
python -m policy.latency_bench ours --ckpt $PROJ/checkpoints/fsc_points_3d_dist_all18/ckpt_0150000.pt \
  $PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0150000.pt --pointer $PROJ/checkpoints/pointer_v1/pointer.pt \
  --obs-out $O/obs.npz --out $O/ours.json
PYTHONPATH=$ROOT/Isaac-GR00T USE_TF=0 HF_HOME=$PROJ/.cache/hf $PROJ/envs/groot/bin/python $REPO/policy/latency_bench.py groot \
  --model-path $PROJ/checkpoints/gr00t_n15_target_only_atomic_seen --repo $REPO --obs $O/obs.npz --execute 16 --out $O/groot.json
echo LATENCY_DONE
