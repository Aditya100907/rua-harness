#!/bin/bash
# Test 3 step 2: wait for the masked fine-tune's final checkpoint, then submit its evaluations (CPU, day):
# sam3 and oracle masks on target / new_style / all_new, and plain (unmasked) on the same sets.
# 3 smoke tasks x 50 episodes, seeds 1000-1049, same as step 1 (NOTE mask_<cond>_<scenes>_maskft_30k).
#   sbatch policy/slurm/mask_ft_when_ready.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --job-name=mask_ft_wait
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/mask_ft_wait_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
RUN=${RUN:-mask_ft_sentence_all18_30k}; STEP=${STEP:-0030000}
C=$PROJ/checkpoints/$RUN/ckpt_$STEP.pt
until [ -f $C ]; do sleep 300; done
sleep 120                                   # let the save finish
echo "$(date) found $C"
cd $REPO
SM="PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave"
for SC in target new_style all_new; do
  RUA_SCENES=$SC HF_HUB_OFFLINE=1 SAM3_THREADS=14 NPROC=4 CKPT=$C NOTE=mask_sam3_${SC}_maskft_30k TASKS="$SM" EPISODES=50 \
    EVAL_ARGS="--save-traj --mask sam3 --mask-refresh 4" sbatch --export=ALL --partition=day --cpus-per-task=64 \
    --mem=180G --time=24:00:00 --job-name=mask_sam3_ft_${SC} --array=0-2 policy/slurm/eval_array.sbatch
  for M in oracle plain; do
    A=""; [ $M = oracle ] && A="--mask oracle"
    RUA_SCENES=$SC HF_HUB_OFFLINE=1 CKPT=$C NOTE=mask_${M}_${SC}_maskft_30k TASKS="$SM" EPISODES=50 \
      EVAL_ARGS="--save-traj $A" sbatch --export=ALL --partition=day --job-name=mask_${M}_ft_${SC} --array=0-2 \
      policy/slurm/eval_array.sbatch
  done
done
