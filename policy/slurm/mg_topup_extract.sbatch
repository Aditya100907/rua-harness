#!/bin/bash
# Research D3 (Nov 30): frames for the first N MimicGen demos of one task in a separate frames dir, so a running
# job that reads $SCR/frames/<Task>__mg (500 demos) is untouched. Every other task in $SCR/frames is symlinked in.
#   TASK=PickPlaceCounterToCabinet N=2000 OUT=$SCR/frames_pp_mg2k sbatch policy/slurm/mg_topup_extract.sbatch
# Train with RUA_FRAMES=$OUT and --mg-episodes-task ${TASK}__mg=$N.
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=mg_topup_extract
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/mg_topup_extract_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
mkdir -p $OUT
for d in $SCR/frames/*; do b=$(basename $d); [ "$b" = "${TASK}__mg" ] || [ -e $OUT/$b ] || ln -s $d $OUT/$b; done
cd $REPO
RUA_FRAMES=$OUT RUA_MG_EPISODES_TASK=${TASK}__mg=$N python -m policy.extract_frames --tasks ${TASK}__mg --cams left wrist \
  && python -c "import json;d=json.load(open('$OUT/${TASK}__mg/DONE'));print('MG_TOPUP_DONE',d['episodes'],d['frames']);assert d['episodes']==$N"
