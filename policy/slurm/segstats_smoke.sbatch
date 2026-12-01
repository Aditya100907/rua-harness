#!/bin/bash
# Smoke test for --composite-seg-stats (per-subtask composite statistics, followups item 1): 200 fine-tune steps
# with the compft args, then check norm_stats.json holds segment_stats (no dead base dims where segments move),
# then one scripted composite episode on DeliverStraw to check the eval path picks the per-subtask stats.
#   sbatch policy/slurm/segstats_smoke.sbatch
#SBATCH --partition=gpu_devel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=segstats_smoke
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/segstats_smoke_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
OUT=$ROOT/runs/segstats_smoke
rm -rf $OUT
COMP="DeliverStraw GetToastedBread KettleBoiling LoadDishwasher PackIdenticalLunches PrepareCoffee PreSoakPan RinseSinkBasin ScrubCuttingBoard SearingMeat SetUpCuttingStation StackBowlsCabinet SteamInMicrowave StirVegetables StoreLeftoversInBowl WashLettuce"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m policy.train --all-tasks --composite-tasks $COMP --composite-frac 0.5 --composite-seg-stats \
  --init-from $PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt --cams left wrist --objective mse \
  --steps 200 --warmup-steps 50 --batch 64 --workers 5 --save-every 200 --log-every 25 --seed 0 --out $OUT || exit 1
python - <<EOF
import json, numpy as np
from policy.data import Quantile
s = json.load(open("$OUT/norm_stats.json"))
seg = s["segment_stats"]
print("per_subtask", len(seg["per_subtask"]), "per_skill", len(seg["per_skill"]), seg["source"][:60])
for n, q in seg["per_subtask"].items():
    qa = Quantile(q["action"]["q01"], q["action"]["q99"])
    print(n, "dead action dims", [int(d) for d in np.where(~qa.valid)[0]])
EOF
python -m policy.composite --ckpt $OUT/ckpt_0000200.pt --tasks DeliverStraw --start 0 --episodes 1 --note segstats_smoke || exit 1
python - <<EOF
import csv, glob, json
f = sorted(glob.glob("$REPO/results/*_policy_only_segstats_smoke.csv"))[-1]
for r in csv.DictReader(open(f)):
    print([(c["name"], c["atomic_stats"], c["stats"]) for c in json.loads(r["chain"])])
EOF
echo SEGSTATS_SMOKE_DONE
