#!/bin/bash
# 18-task point-map policy (fsc_points_3d_dist_all18), Nov 30. Runs after the depth3 re-render of the 15 non-smoke
# tasks (afterany on rerender_array.sbatch with RUA_DEPTH_OUT=$SCR/depth3 CAMS="left wrist"):
#   1. every task has a depth3 file for every labelled episode ($SCR/labels_center/<task>.jsonl line count);
#      if not, resubmit the re-render for the tasks still short (it resumes) and this job after it (ROUND <= 3)
#   2. depth spot check on the new tasks (policy/check_depth.py, left + wrist, hindsight grasp within 5 cm)
#   3. one points_3d_dist sample per task through CommandDataset (NavigateKitchen included: place = base goal)
#   4. the training line goes into runs/queue.txt (the watcher starts it under the GPU cap)
#   sbatch --dependency=afterany:<rerender job> policy/slurm/pm_all18_enqueue.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=pm18_enqueue
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/pm18_enqueue_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
ROUND=${ROUND:-1}
RUN=fsc_points_3d_dist_all18
D3=$SCR/depth3
SMOKE="OpenDrawer PickPlaceCounterToCabinet TurnOnMicrowave"
short=""
for t in $ALL_TASKS; do
  n=$(wc -l < $SCR/labels_center/$t.jsonl)
  h=$(ls $D3/$t 2>/dev/null | grep -c '^episode_.*\.npz$')
  echo "$t depth3 $h / labels $n"
  [ "$h" -ge "$n" ] || short="$short $t"
done
if [ -n "$short" ]; then
  if [ "$ROUND" -ge 3 ]; then echo "PM18_ENQUEUE_SKIPPED: still short after $ROUND rounds:$short"; exit 1; fi
  k=$(echo $short | wc -w)
  j=$(TASKS="$short" RUA_DEPTH_OUT=$D3 CAMS="left wrist" sbatch --parsable --time=06:00:00 \
      --array=0-$((12 * k - 1))%60 $REPO/policy/slurm/rerender_array.sbatch)
  ROUND=$((ROUND + 1)) sbatch --dependency=afterany:$j $REPO/policy/slurm/pm_all18_enqueue.sbatch
  echo "PM18_RERENDER_AGAIN round $ROUND tasks:$short job $j"; exit 0
fi
NEW=""; for t in $ALL_TASKS; do [[ " $SMOKE NavigateKitchen " == *" $t "* ]] || NEW="$NEW $t"; done
python -m policy.check_depth --tasks $NEW --cams left wrist --depth $D3 --labels $SCR/labels --n 20 \
  --out $ROOT/runs/depth_spotcheck/depth3_all18_$(date +%Y-%m-%d).json | grep -v '^{' | tee /tmp/pm18_spot_$$.txt
grep -q "SPOTCHECK PASS" /tmp/pm18_spot_$$.txt || { echo "PM18_ENQUEUE_SKIPPED: depth spot check failed"; exit 1; }
python - <<PY || { echo "PM18_ENQUEUE_SKIPPED: CommandDataset sample failed"; exit 1; }
import os
os.environ["RUA_DEPTH"] = "$D3"
import numpy as np
from policy.data import RoboCasaDataset
from policy.variants import CommandDataset
for t in "$ALL_TASKS".split():
    ds = RoboCasaDataset([t], cams=("left", "wrist"), episodes={t: [0, 1]}, quantiles="dataset")
    cd = CommandDataset(ds, "points_3d_dist", labels_dir="$SCR/labels_center")
    s = cd[len(cd) // 2]
    im = np.asarray(s["images"])
    print(t, "images", im.shape, im.dtype, "grasp-chan max", int(im[..., 0].max()), "place-chan max",
          int(im[..., 1].max()), "text", repr(s["text"]), flush=True)
    assert im.shape[0] == 2 and im.shape[-1] == 3 and im.dtype == np.uint8
PY
if [ -d $PROJ/checkpoints/$RUN ] || grep -q "| $RUN |" $ROOT/runs/queue.txt $ROOT/runs/queue_done.txt; then
  echo "already queued or run: $RUN"; exit 0
fi
{
echo "# TABLE: new-kitchen generalization (multi-step in new kitchens needs an 18-task policy with the input that survives new kitchens): points_3d_dist on all 18 tasks, 300k from scratch; one change vs fs_mse_sentence_all18 (format; labels_center + depth3), same recipe as fsc_points_3d_dist (all demos, as the 18-task sentence run). Followups item 34"
echo "A | $RUN | --format points_3d_dist --all-tasks --steps 300000 --batch 64 --save-every 10000 --cams left wrist --quantiles dataset --objective mse --labels-dir $SCR/labels_center --depth-dir $D3 --seed 0"
} >> $ROOT/runs/queue.txt
echo "PM18_ENQUEUED $RUN $(date)"
