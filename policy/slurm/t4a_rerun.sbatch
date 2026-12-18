#!/bin/bash
# T4a (orders Dec 18): rerun selected eval episodes with frames every 4 steps (policy/t4_select.py selection).
# One array element per (run, task) pair, listed in $SCR/t4a/pairs.txt; resumable (RUA_RESUME skips seeds in the CSV).
#   sbatch --array=0-71%4 policy/slurm/t4a_rerun.sbatch
#SBATCH --partition=scavenge
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=t4a
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/t4a_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
echo "HOST $(hostname) $(sinfo -N -n $(hostname -s) -h -o %f 2>/dev/null | grep -o "cpugen:[a-z]*" | head -1)"   # CPU generation changes rollouts (Dec 18)
cd $REPO
T4=${T4:-$SCR/t4a}; SEL=$T4/selection.json
read NOTE TASK <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $T4/pairs.txt)"
[ -n "$TASK" ] || { echo "no pair at $SLURM_ARRAY_TASK_ID"; exit 2; }
CK=$PROJ/checkpoints/$(python -c "import json; print(json.load(open('$SEL'))['runs']['$NOTE']['ckpt'])")
SEEDS=$(python -c "import json; print(' '.join(map(str, json.load(open('$SEL'))['runs']['$NOTE']['tasks']['$TASK'])))")
D=$T4/$NOTE; mkdir -p $D || { sleep 30; mkdir -p $D; } || { echo "cannot create $D"; exit 1; }
echo "$NOTE $TASK ckpt $CK seeds $(echo $SEEDS | wc -w) on $(hostname)"
export RUA_RESUME=1
NPROC=${NPROC:-8}
for s in $(seq 0 $((NPROC - 1))); do
  python -m policy.eval --ckpt $CK --tasks $TASK --episodes 50 --seed0 1000 --only-seeds $SEEDS --shard $s --nshards $NPROC \
    --video 0 --save-frames 4 --post-success ${POST:-24} --outdir $D --out $D/${TASK}_shard$s.csv > $D/${TASK}_shard$s.log 2>&1 &
done
wait
# fail loudly (Dec 18: a transient quota error once made every shard die and the element still read COMPLETED)
WANT=$(echo $SEEDS | wc -w)
HAVE=$(python -c "
import csv, glob
print(len({r['seed'] for f in glob.glob('$D/${TASK}_shard*.csv') for r in csv.DictReader(open(f)) if r.get('success') in ('0','1')}))")
echo "rows $HAVE of $WANT"
[ "$HAVE" -ge "$WANT" ] || { echo "T4A_INCOMPLETE $NOTE $TASK"; exit 1; }
echo T4A_DONE $NOTE $TASK
