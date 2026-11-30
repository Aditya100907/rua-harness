#!/bin/bash
# Frames of the MimicGen demos (<Task>__mg, the first RUA_MG_EPISODES = 500 demos; policy/paths.py), cameras left and
# wrist (what the 18-task sentence runs train on), one task per array index in mg_download.sbatch's order.
#   sbatch --array=0-16 --dependency=aftercorr:<download array> policy/slurm/mg_extract.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --job-name=mg_extract
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/mg_extract_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
MG_TASKS=(CloseBlenderLid CloseFridge CloseToasterOvenDoor CoffeeSetupMug OpenCabinet OpenDrawer OpenStandMixerHead
  PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceDrawerToCounter PickPlaceSinkToCounter
  PickPlaceToasterToCounter SlideDishwasherRack TurnOffStove TurnOnElectricKettle TurnOnMicrowave TurnOnSinkFaucet)
export RUA_MG_EPISODES=${RUA_MG_EPISODES:-500}
T=${MG_TASKS[$SLURM_ARRAY_TASK_ID]}__mg
python -m policy.extract_frames --tasks $T --cams left wrist && [ -f $SCR/frames/$T/DONE ] && echo "MG_EXTRACT_DONE $T" \
  || { echo "MG_EXTRACT_FAILED $T"; exit 1; }
