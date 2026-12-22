#!/bin/bash
# Research 429 arms L2/L3 (and solo controls L2s/L3s): a public LIBERO VLA server on one A40, our LIBERO loop as the
# client on the same node.
#   KIND=pi05|groot17 CMD=episode|solo TASKS="0 2 3" SCENES=1 START=0 VIDEO=1 NOTE=l2_wire1 ARGS="..." \
#     sbatch --comment="item2 L2 | wiring | ~1 SU" policy/slurm/libero_vla.sbatch
#SBATCH --job-name=libero_vla
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/libero_vla_%j.out
#SBATCH --partition=gpu
#SBATCH --constraint=gpu:a40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=6:00:00
set -uo pipefail
PROJ=/nfs/roberts/project/pi_dr877/ak3288
SCR=/nfs/roberts/scratch/pi_dr877/ak3288
REPO=$PROJ/apollo-lab/rua-harness
KIND=${KIND:?pi05 or groot17}
CMD=${CMD:-episode}
case "$KIND" in
  pi05)    VENV=$PROJ/envs/lerobot_pi;  MODEL=$PROJ/checkpoints/vla_libero10/lerobot_pi05_libero_finetuned_v044;;
  groot17) VENV=$PROJ/envs/groot_n17;   MODEL=$PROJ/checkpoints/vla_libero10/nvidia_GR00T-N1.7-LIBERO/libero_10
           export PYTHONPATH=$PROJ/apollo-lab/Isaac-GR00T-n17;;
esac
export HF_HOME=$SCR/cache/hf_home HF_HUB_CACHE=$SCR/cache/hf HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export RUA_VLA_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
PORT=$((6100 + SLURM_JOB_ID % 800))
nvidia-smi -L
echo "kind $KIND cmd $CMD model $MODEL port $PORT on $(hostname)"
$VENV/bin/python -P -u $REPO/policy/libero/vla.py serve --kind $KIND --model-path $MODEL --addr 127.0.0.1:$PORT \
  > $PROJ/apollo-lab/logs/libero_vla_${SLURM_JOB_ID}_server.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  grep -q VLA_SERVER_READY $PROJ/apollo-lab/logs/libero_vla_${SLURM_JOB_ID}_server.log && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -40 $PROJ/apollo-lab/logs/libero_vla_${SLURM_JOB_ID}_server.log; exit 1; }
  sleep 10
done
grep VLA_SERVER_READY $PROJ/apollo-lab/logs/libero_vla_${SLURM_JOB_ID}_server.log || { echo "server not ready"; exit 1; }
unset PYTHONPATH
source $REPO/policy/slurm/libero_common.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# the simulator client renders with mesa's software EGL device, as our own LIBERO evals do (same images for every
# arm); it needs no CUDA, and robosuite 1.4.1 asserts MUJOCO_EGL_DEVICE_ID is in CUDA_VISIBLE_DEVICES when that is
# set (job 38140290 failed on it), so the client runs with CUDA_VISIBLE_DEVICES empty. The server keeps the GPU.
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export MUJOCO_EGL_DEVICE_ID=$(CUDA_VISIBLE_DEVICES= python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
echo "client: software EGL device $MUJOCO_EGL_DEVICE_ID"
case " $CMD " in *" episode "*) module load ycrc-llm >/dev/null 2>&1; echo "endpoint ${OPENAI_BASE_URL:-none}";; esac
cd $REPO
RC=0
for C in $CMD; do      # several commands share one server: CMD="solo episode" -> notes ${NOTE}_solo, ${NOTE}_episode
  N=$NOTE; [ $(echo $CMD | wc -w) -gt 1 ] && N=${NOTE}_$C
  CUDA_VISIBLE_DEVICES= python -m policy.libero.full_system $C --policy $KIND --vla 127.0.0.1:$PORT --render-size 256 \
    --tasks ${TASKS:-0 2 3} --scenes ${SCENES:-1} --start ${START:-0} --video ${VIDEO:-1} \
    --epdir $SCR/full_system_v2/$N --out $REPO/results/parts/fsv2_${N}.csv --note $N ${ARGS:-} || RC=$?
done
kill $SRV 2>/dev/null
echo "LIBERO_VLA_DONE rc $RC"
exit $RC
