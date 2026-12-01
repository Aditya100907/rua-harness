#!/bin/bash
# Time SAM 3 on CPU (policy/sam3_worker.py --bench) on 3 frames from the frame store, at resolution RES
# with THREADS threads. For test-time masking (docs/research_journal.md, test 3): is a CPU worker per eval job fast enough?
#   RES=1008 THREADS=16 sbatch policy/slurm/sam3_cpu_bench.sbatch
#SBATCH --partition=day
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --job-name=sam3_cpu_bench
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/sam3_cpu_bench_%j.out
set -eo pipefail
PROJ=/nfs/roberts/project/pi_dr877/ak3288; SCR=/nfs/roberts/scratch/pi_dr877/ak3288
RUA=$PROJ/apollo-lab/rua-harness; PY=$PROJ/envs/sam3/bin/python
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=$SCR/cache/hf
OUT=$SCR/tmp/sam3_bench_$SLURM_JOB_ID.npy; mkdir -p $SCR/tmp
$PY - <<PY
import io, numpy as np
from PIL import Image
fr = "$SCR/frames"
out = []
for t in ["OpenDrawer", "TurnOnMicrowave", "PickPlaceCounterToCabinet"]:
    idx = np.load(f"{fr}/{t}/left.idx.npy")
    with open(f"{fr}/{t}/left.bin", "rb") as f:
        f.seek(int(idx[0])); b = f.read(int(idx[1] - idx[0]))
    out.append(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")))
np.save("$OUT", np.stack(out))
print("frames", np.stack(out).shape)
PY
for R in ${RES:-1008 672}; do
  echo "== resolution $R threads ${THREADS:-16}"
  $PY $RUA/policy/sam3_worker.py --ckpt $SCR/models/sam3/sam3.pt --resolution $R --threads ${THREADS:-16} \
    --bench $OUT --prompts drawer microwave cabinet "honey bottle" || echo "resolution $R failed"
done
