#!/bin/bash
# Agent plus policy on composite tasks (policy/commander/composite_agent.py): one task per array index, NPROC
# parallel processes on one CPU node, each running a slice of the demo scenes (policy on CPU).
#   ENDPOINT=ycrc TASKS="StackBowlsCabinet KettleBoiling WashLettuce DeliverStraw" sbatch --array=0-3 \
#       policy/slurm/composite_agent_array.sbatch           # Yale's hosted Qwen3.8-Flash-Next (module ycrc-llm)
#   ENDPOINT=self TASKS=... sbatch --array=0-3 --dependency=after:<vlm server job> ...   # runs/vlm_server.txt
# Env: CKPT, EPISODES (20), START (0), NPROC (5), NOTE, AGENT_ARGS (more composite_agent.py flags).
# Output: results/<date>_agent_plus_policy_composite_<NOTE>_<task>.csv; per shard in results/parts/.
#SBATCH --partition=day
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --job-name=comp_agent
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/comp_agent_%A_%a.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
T=($TASKS)
TASK=${T[$SLURM_ARRAY_TASK_ID]}
EPISODES=${EPISODES:-20}; START=${START:-0}; NPROC=${NPROC:-5}; WAIT_MIN=${WAIT_MIN:-60}
CKPT=${CKPT:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3   # no CUDA_VISIBLE_DEVICES= here: an empty value breaks robosuite EGL device choice
# scavenge can place a CPU job on a GPU node with no GPU allocated: hardware EGL then fails, so use mesa's software
# device there (same fix as scripts/vlm_strength_client.sh, Nov 29)
if nvidia-smi -L > /dev/null 2>&1 && [ -z "${SLURM_JOB_GPUS:-}" ]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "== GPU node without a GPU: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
if [ "${ENDPOINT:-ycrc}" = ycrc ]; then
  module load ycrc-llm >/dev/null 2>&1
  source $REPO/policy/slurm/llm_slots.sh    # at most $LLM_SLOTS requests in flight across all our jobs (default 4)
  URL=$OPENAI_BASE_URL; MODEL=${MODEL:-Qwen3.8-Flash-Next}; KEY=(--api-key-env OPENAI_API_KEY)
  NOTE=${NOTE:-flash_ycrc}
else
  ADDR=$ROOT/runs/vlm_server${TAG:+_$TAG}.txt
  for i in $(seq 1 $((WAIT_MIN * 6))); do [ -f $ADDR ] && break; sleep 10; done
  [ -f $ADDR ] || { echo "no server address after $WAIT_MIN min"; exit 1; }
  URL=$(sed -n 2p $ADDR | cut -d' ' -f2); MODEL=vlm; KEY=()
  NOTE=${NOTE:-qwen3vl8b}
fi
echo "task $TASK note $NOTE ckpt $CKPT scenes $START..$((START+EPISODES-1)) nproc $NPROC endpoint $URL model $MODEL on $(hostname)"
D=$REPO/results/parts/comp_agent_${NOTE}_${TASK}
mkdir -p $D
per=$(( (EPISODES + NPROC - 1) / NPROC ))
for s in $(seq 0 $((NPROC-1))); do
  a=$((START + s * per)); n=$per
  [ $((a + n)) -gt $((START + EPISODES)) ] && n=$((START + EPISODES - a))
  [ $n -le 0 ] && continue
  python -m policy.commander.composite_agent --ckpt $CKPT --tasks $TASK --start $a --episodes $n --url "$URL" \
    --model "$MODEL" "${KEY[@]}" --note ${NOTE} --out $D/shard$s.csv --epdir $ROOT/runs/composite_agent/$NOTE \
    ${AGENT_ARGS:-} > $D/shard$s.log 2>&1 &
done
wait
python - <<PY
import csv, glob
rows = []
for f in sorted(glob.glob("$D/shard*.csv")):
    rows += list(csv.DictReader(open(f)))
rows = list({int(r["episode"]): r for r in rows}.values())   # a requeued shard reruns its scenes: keep the last row
rows.sort(key=lambda r: int(r["episode"]))
out = "$REPO/results/$(date +%F)_agent_plus_policy_composite_${NOTE}_${TASK}.csv"
if rows:
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("EVAL_DONE", "$TASK", sum(int(r["success"]) for r in rows), "/", len(rows), out)
PY
