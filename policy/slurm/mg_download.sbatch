#!/bin/bash
# RoboCasa v1.0.1 MimicGen datasets (pretrain split, source "mg"; 10000 demos per task, 5000 for OpenCabinet) for
# our 17 atomic tasks that have one (NavigateKitchen has none), to scratch, one task per array index.
#   sbatch --array=0-16%3 policy/slurm/mg_download.sbatch
# Tar sizes (Box, Nov 29): 2.9 to 11.4 GB per task, 106.9 GB total. docs/varied_starts.md.
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --job-name=mg_dl
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/mg_dl_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
MG_TASKS=(CloseBlenderLid CloseFridge CloseToasterOvenDoor CoffeeSetupMug OpenCabinet OpenDrawer OpenStandMixerHead
  PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceDrawerToCounter PickPlaceSinkToCounter
  PickPlaceToasterToCounter SlideDishwasherRack TurnOffStove TurnOnElectricKettle TurnOnMicrowave TurnOnSinkFaucet)
T=${MG_TASKS[$SLURM_ARRAY_TASK_ID]}
echo "mg download $T $(date) on $(hostname)"
yes y | python -m robocasa.scripts.download_datasets --split pretrain --source mimicgen --tasks $T
d=$(ls -d $SCR/datasets/v1.0/pretrain/atomic/$T/*/mg/demo/*/lerobot 2>/dev/null | tail -1)
if [ -n "$d" ] && [ -f $d/meta/info.json ]; then echo "MG_DL_DONE $T $d $(du -sh $d | cut -f1) $(date)"
else echo "MG_DL_FAILED $T"; exit 1; fi
