#!/bin/bash
# Multi-step scoring of one checkpoint, no homing anywhere (varied-starts helper, Nov 29; docs/varied_starts.md):
#   (ii) chain ladders, gated (next sentence when the step passes, no reset) and step 2 alone, on the chains and
#        seeds of results/parts/ladder_sentence_all18_300k (cab, sink, fix; seeds 2000-2094)
#   (iii) hand-off from the HexaShell agent's poses (agent) and from the demo start (start), 18 tasks x last 25 demos,
#        as the 18-task hand-off runs of fs_mse_sentence_all18 300k (journal Nov 29 15:00 and 16:00)
# The key number: ladder step 2 after a passed step 1 (gated), against 1/64 for fs_mse_sentence_all18 300k.
#   bash policy/slurm/multistep_score.sh <ckpt> <note>      (prints the job ids)
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh > /dev/null 2>&1
CKPT=$1; NOTE=$2
[ -f "$CKPT" ] && [ -n "$NOTE" ] || { echo "usage: multistep_score.sh <ckpt> <note>"; exit 1; }
cd $REPO
CELLS="cab:gated sink:gated fix:gated cab:alone2 sink:alone2 fix:alone2"
j1=$(CKPT=$CKPT NOTE=$NOTE EPISODES=95 SEED0=2000 CELLS="$CELLS" sbatch --parsable --export=ALL \
     --job-name=ladder_$NOTE --array=0-5 policy/slurm/ladder_array.sbatch)
NT=$(echo $ALL_TASKS | wc -w)
j2=$(SPLIT_CONDS=1 CKPT=$CKPT TASKS="$ALL_TASKS" SCENES=$ROOT/runs/all18_last25.json CONDS="start agent" EPISODES=25 \
     NOTE=$NOTE HANDOFF_ARGS="--agent-offsets $ROOT/runs/handoff_agent_offsets.json" sbatch --parsable --export=ALL \
     --job-name=handoff_$NOTE --array=0-$((NT*2-1)) policy/slurm/handoff_array.sbatch)
echo "ladder:$j1 handoff:$j2"
