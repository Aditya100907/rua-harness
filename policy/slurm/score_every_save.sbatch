#!/bin/bash
# Score every save of a run on its own tasks (research D3: per-save skill rates of narrow4; the watcher scores
# runs of more than 3 tasks only every 50k). Waits for each checkpoint in turn, submits eval_array on target
# (EPISODES per task, 100 at the final save), marks $D/scored/<step>_saves (its own marker: the watcher touches $D/scored/<step> also for saves it skips).
#   RUN=narrow4_mg_sentence_150k EVERY=10000 sbatch policy/slurm/score_every_save.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=score_saves
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/score_saves_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
D=$PROJ/checkpoints/$RUN
EVERY=${EVERY:-10000}; EPISODES=${EPISODES:-50}
until [ -f $D/config.json ]; do sleep 300; done
TOTAL=$(python -c "import json;print(json.load(open('$D/config.json'))['steps'])")
TASKS=$(python -c "import json;print(' '.join(json.load(open('$D/config.json'))['tasks']))")
NT=$(echo $TASKS | wc -w)
cd $REPO
mkdir -p $D/scored
for ((s=EVERY; s<=TOTAL; s+=EVERY)); do
  F=$(printf "%s/ckpt_%07d.pt" $D $s)
  until [ -f $F ]; do sleep 300; done
  sleep 60
  [ -f $D/scored/${s}_saves ] && { echo "$s already scored"; continue; }
  E=$EPISODES; [ $s = $TOTAL ] && E=100
  j=$(CKPT=$F TASKS="$TASKS" EPISODES=$E sbatch --parsable --export=ALL --partition=day,scavenge \
      --job-name=eval_${RUN}_$s --array=0-$((NT-1)) policy/slurm/eval_array.sbatch)
  touch $D/scored/${s}_saves $D/scored/$s
  echo "$(date) $s -> $j"
done
