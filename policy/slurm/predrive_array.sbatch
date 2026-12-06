#!/bin/bash
# Standing orders "Framing" test 2 (policy/predrive_eval.py): one (scenes, mode, task) per array index, NPROC shards.
#   CELLS="new_layout:seen:OpenDrawer target:plain:TurnOnMicrowave ..." sbatch --array=0-N policy/slurm/predrive_array.sbatch
# scenes "target" = RUA_SCENES unset (the dataset's own target split). Env: CKPT, POINTER, EPISODES (50), SEED0 (1000),
# NPROC (10), NOTE. Output: results/parts/predrive_<NOTE>/<scenes>_<mode>_<task>_shard*.csv
#SBATCH --partition=day
#SBATCH --cpus-per-task=20
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --job-name=predrive
#SBATCH --requeue
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/predrive_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
C=($CELLS)
CELL=${C[$SLURM_ARRAY_TASK_ID]}
IFS=: read SC MODE TASK <<< "$CELL"
EPISODES=${EPISODES:-50}; SEED0=${SEED0:-1000}; NPROC=${NPROC:-10}; NOTE=${NOTE:-sentence_all18_300k}
CKPT=${CKPT:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
POINTER=${POINTER:-$PROJ/checkpoints/pointer_v1/pointer.pt}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
if [ "$SC" = target ]; then unset RUA_SCENES; else export RUA_SCENES=$SC; fi
D=$REPO/results/parts/predrive_$NOTE
mkdir -p $D
echo "cell $SC $MODE $TASK ckpt $CKPT seeds $SEED0+$EPISODES nproc $NPROC on $(hostname)"
for s in $(seq 0 $((NPROC-1))); do
  python -m policy.predrive_eval --ckpt $CKPT --pointer $POINTER --mode $MODE --task $TASK --seed0 $SEED0 \
    --episodes $EPISODES --shard $s --nshards $NPROC --device cpu --note predrive_$NOTE \
    --out $D/${SC}_${MODE}_${TASK}_shard$s.csv > $D/${SC}_${MODE}_${TASK}_shard$s.log 2>&1 &
done
wait
echo PREDRIVE_DONE $SC $MODE $TASK
