#!/bin/bash
# Research D3 control (Nov 30): when narrow4_mg_sentence_150k has its final save, launch narrow4_mg_ft30k: the same
# fine-tune as narrow4_mg_ppmg2k_ft30k (d3_topup_wait.sbatch) without the pick-place MimicGen top-up (500 demos for
# every task, the standard frames). Separates the extra pick-place data from 30k more steps.
#   sbatch policy/slurm/d3_control_wait.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=d3_ctrl_wait
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/d3_ctrl_wait_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
BASE=$PROJ/checkpoints/narrow4_mg_sentence_150k/ckpt_0150000.pt
RUN=${RUN:-narrow4_mg_ft30k}
until [ -f $BASE ]; do sleep 300; done
sleep 120
[ -f $PROJ/checkpoints/$RUN/config.json ] && { echo "$RUN already started"; exit 0; }
cd $REPO
A="--format sentence --tasks OpenCabinet PickPlaceCounterToCabinet OpenDrawer TurnOnSinkFaucet --mg-tasks OpenCabinet__mg PickPlaceCounterToCabinet__mg OpenDrawer__mg TurnOnSinkFaucet__mg --mg-episodes 500 --cams left wrist --objective mse --quantiles dataset --steps 30000 --batch 64 --workers 5 --save-every 10000 --seed 0 --init-from $BASE"
mkdir -p $PROJ/checkpoints/$RUN; echo A > $PROJ/checkpoints/$RUN/pool.txt; echo "$A" > $PROJ/checkpoints/$RUN/args.txt
j=$(POOL=A bash policy/slurm/launch_train.sh $RUN "$A")
echo "$(date) launched $RUN -> $j"
RUN=$RUN EVERY=10000 sbatch --export=ALL policy/slurm/score_every_save.sbatch
