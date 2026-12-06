#!/bin/bash
# Research D3 (Nov 30): when narrow4_mg_sentence_150k has its final save and the 2,000-demo pick-place MimicGen
# frames exist ($SCR/frames_pp_mg2k, mg_topup_extract.sbatch), launch the pick-place top-up fine-tune (pool A) and
# its per-save scoring. One change vs the control narrow4_mg_ft30k: pick-place MimicGen 500 -> 2000 demos.
#   sbatch policy/slurm/d3_topup_wait.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=d3_wait
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/d3_wait_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
BASE=$PROJ/checkpoints/narrow4_mg_sentence_150k/ckpt_0150000.pt
FR=$SCR/frames_pp_mg2k
RUN=${RUN:-narrow4_mg_ppmg2k_ft30k}
until [ -f $BASE ] && [ -f $FR/PickPlaceCounterToCabinet__mg/DONE ]; do sleep 300; done
sleep 120
[ -f $PROJ/checkpoints/$RUN/config.json ] && { echo "$RUN already started"; exit 0; }
cd $REPO
A="--format sentence --tasks OpenCabinet PickPlaceCounterToCabinet OpenDrawer TurnOnSinkFaucet --mg-tasks OpenCabinet__mg PickPlaceCounterToCabinet__mg OpenDrawer__mg TurnOnSinkFaucet__mg --mg-episodes 500 --mg-episodes-task PickPlaceCounterToCabinet__mg=2000 --frames-base $FR --cams left wrist --objective mse --quantiles dataset --steps 30000 --batch 64 --workers 5 --save-every 10000 --seed 0 --init-from $BASE"
j=$(bash policy/slurm/launch_train.sh $RUN "$A")
echo A > $PROJ/checkpoints/$RUN/pool.txt
echo "$(date) launched $RUN -> $j"
RUN=$RUN EVERY=10000 sbatch --export=ALL policy/slurm/score_every_save.sbatch
