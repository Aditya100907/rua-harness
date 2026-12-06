#!/bin/bash
# Wait for a run's final checkpoint, then run policy/slurm/multistep_score.sh on it once and set the watcher's
# scored/multistep marker (so watcher block 2e, once the watcher is restarted, does not submit it again).
#   RUN=compft_sentence_all18_60k_segstats sbatch policy/slurm/multistep_when_ready.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=23:00:00
#SBATCH --job-name=ms_wait
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/ms_wait_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
D=$PROJ/checkpoints/$RUN
want=$(python -c "import json;print(json.load(open('$D/config.json'))['steps'])")
F=$(printf "%s/ckpt_%07d.pt" $D $want)
while [ ! -f $F ]; do sleep 600; done
sleep 120                                   # the checkpoint is written by rename; give the filesystem a moment
mkdir -p $D/scored
if [ -f $D/scored/multistep ]; then echo "already scored: $RUN"; exit 0; fi
touch $D/scored/multistep
bash $REPO/policy/slurm/multistep_score.sh $F ${RUN}_${want}
