#!/bin/bash
# T3b (orders Dec 18): depth of the twin scenes for the point-map formats (policy/twin_data.py depth).
#   sbatch --array=0-25 policy/slurm/twin_depth.sbatch                 # 20 demos per index, resumes
#   STAGE=check sbatch --dependency=afterok:<array> ...                # every file there, labels, one loader pass
#SBATCH --partition=day,scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --job-name=twin_depth
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/twin_depth_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export LP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if nvidia-smi -L > /dev/null 2>&1; then   # CPU job on a GPU node: software EGL (as eval_array.sbatch)
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
cd $REPO
D=${DEPTH_DIR:-$SCR/depth3}; L=${LABELS_DIR:-$SCR/labels_center}; T=PickPlaceCounterToCabinetTwin
if [ "${STAGE:-render}" = render ]; then
  exec python -m policy.twin_data depth --chunk $SLURM_ARRAY_TASK_ID --chunk-size ${CHUNK:-20} --depth-dir $D
fi
set -e
N=$(wc -l < $SCR/frames/$T/twin_meta.jsonl); H=$(ls $D/$T/episode_*.npz | wc -l)
echo "depth files $H of $N"; [ "$H" = "$N" ]
[ -f $L/$T.jsonl ] || python -m policy.twin_data labels --labels $L
export RUA_DEPTH=$D
python - <<PY
import json, numpy as np
from policy import twin_data as td
from policy.label_commands import load_labels
from policy.rerender import PointMapStore
a, b = load_labels(td.SOURCE, "$L"), load_labels(td.TASK, "$L")
assert len(a) == len(b) and all(x["grasp_world"] == y["grasp_world"] for x, y in zip(a, b)), "twin labels differ from $L"
eps = json.load(open("$ROOT/runs/twin_mix_train.json"))
print({k: len(v) for k, v in eps.items()})
s, meta = PointMapStore(), td.load_meta()
far, px = 0, []
for e in eps[td.TASK][::20]:
    d0, d1 = s.depth(td.SOURCE, e, 0, "left"), s.depth(td.TASK, e, 0, "left")
    px.append(int((np.nan_to_num(np.abs(d0 - d1), nan=1.0) > .002).sum()))
print("left pixels the twin changes at frame 0:", px)
assert np.median(px) > 30, "twin not in the depth"
print("TWIN_DEPTH_OK")
PY
