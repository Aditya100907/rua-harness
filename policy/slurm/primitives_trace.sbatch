#!/bin/bash
# Primitives track (D46): replay demos and record gripper-target contacts for segmentation (policy/primitives.py).
# One array index = one task x one block of 100 demos. TASKS env (space separated) defaults to the 17 arm tasks.
#   sbatch --array=0-84%20 policy/slurm/primitives_trace.sbatch
#SBATCH --partition=day,week,scavenge
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=prim_trace
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/prim_trace_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
TASKS=(${TASKS:-PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave PickPlaceSinkToCounter OpenCabinet TurnOnSinkFaucet CloseBlenderLid CloseFridge CloseToasterOvenDoor CoffeeSetupMug OpenStandMixerHead PickPlaceCounterToStove PickPlaceDrawerToCounter PickPlaceToasterToCounter SlideDishwasherRack TurnOffStove TurnOnElectricKettle})
i=$SLURM_ARRAY_TASK_ID
T=${TASKS[$((i / 5))]}
A=$(( (i % 5) * 100 ))
python -m policy.primitives trace --tasks $T --eps $A-$((A + 99)) 2>&1 | grep -v WARN
