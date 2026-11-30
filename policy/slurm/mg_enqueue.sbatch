#!/bin/bash
# After every MimicGen task is downloaded and extracted (afterok on mg_extract.sbatch): start-state spread of every
# training source (scripts/start_spread.py -> runs/start_spread_mg.json), then the varied-starts training line goes into
# runs/queue.txt (the watcher launches it under its caps). docs/varied_starts.md.
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=mg_enqueue
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/mg_enqueue_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export RUA_MG_EPISODES=500
MG="CloseBlenderLid CloseFridge CloseToasterOvenDoor CoffeeSetupMug OpenCabinet OpenDrawer OpenStandMixerHead PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceDrawerToCounter PickPlaceSinkToCounter PickPlaceToasterToCounter SlideDishwasherRack TurnOffStove TurnOnElectricKettle TurnOnMicrowave TurnOnSinkFaucet"
COMP="DeliverStraw GetToastedBread KettleBoiling LoadDishwasher PackIdenticalLunches PrepareCoffee PreSoakPan RinseSinkBasin ScrubCuttingBoard SearingMeat SetUpCuttingStation StackBowlsCabinet SteamInMicrowave StirVegetables StoreLeftoversInBowl WashLettuce"
SRC=""; for t in $MG; do SRC="$SRC $t ${t}__mg"; done; for c in $COMP; do SRC="$SRC composite:$c"; done
python $REPO/scripts/start_spread.py --sources $SRC --out $ROOT/runs/start_spread_mg.json
python -c "import json,sys; d=json.load(open('$ROOT/runs/start_spread_mg.json')); bad=[k for k,v in d.items() if k.endswith('__mg') and 'error' in v]; print('MG load errors:', bad); sys.exit(1 if bad else 0)" \
  || { echo "MG_ENQUEUE_SKIPPED: a MimicGen table did not load (see runs/start_spread_mg.json)"; exit 1; }
MGT=""; for t in $MG; do MGT="$MGT ${t}__mg"; done
RUN=vs_mg_sentence_all18_60k
if [ -d $PROJ/checkpoints/$RUN ] || grep -q "| $RUN |" $ROOT/runs/queue.txt; then echo "already queued or run: $RUN"; exit 0; fi
{
echo "# Varied starts (Adi, Nov 29, multi-step first; docs/varied_starts.md): compft_sentence_all18_60k_segstats + RoboCasa MimicGen demos (17 tasks, first 500 each, pretrain kitchens). One change vs compft: --mg-tasks"
echo "S | $RUN | --all-tasks --composite-tasks $COMP --composite-frac 0.5 --composite-seg-stats --mg-tasks$MGT --mg-episodes 500 --init-from $PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt --cams left wrist --objective mse --steps 60000 --warmup-steps 1000 --batch 64 --workers 5 --save-every 2500 --seed 0"
} >> $ROOT/runs/queue.txt
echo "MG_ENQUEUED $RUN $(date)"
