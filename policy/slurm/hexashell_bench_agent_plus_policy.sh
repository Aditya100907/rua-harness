#!/bin/bash
# Condition (c), agent plus policy: William's agent-alone baseline job (agent/hexashell/slurm/baseline.sh on
# origin/cursor/hexashell-baseline-6294) with our run_skill bridge on. Same module, model, endpoint, split,
# config/benches.yml defaults (reasoning_effort high, skills false, 40 replies, 2 h), SAM 3 on the episode's
# GPU at port 18300, one episode at a time. Added: our policy service on CPU in the same job (float64 chunks,
# as in (b)), and RUA_POLICY_SOCKET / RUA_HARNESS for HexaShell's simulator server, which switch the prompt
# to 03_api.skill.md and make robot.run_skill public.
#   sbatch --export=ALL,TASKS=OpenDrawer,SEEDS="1000" policy/slurm/hexashell_bench_agent_plus_policy.sh
# Records: $HX/results/agent_plus_policy_<SPLIT>/<TAG>/; skips a seed that has a result.json, like his.
# SPLIT=pretrain (default, William's first baseline) or target (his target run, job 35105082; needs
# setup/patches/hexashell_target_split.patch, which apply_hexashell_bench.sh applies):
#   sbatch --export=ALL,SPLIT=target,SKILL_HOME=1,TAG=target_sentence_all18_300k_home,CONDITION=agent_plus_policy_target_home ...
# Each job holds one of the 4 shared ycrc-llm slots for its whole run (policy/slurm/llm_slots.sh,
# docs/vlm_commander.md "Sharing Yale's endpoint"), so at most 4 of our endpoint users run at once.
# PROMPT_VARIANT=skill (prompt v2, default), skill_first (prompt v3, docs/hexashell_changes.md 2b) or skill_v4 (prompt v4, 2c);
# give each variant its own TAG:
#   sbatch --export=ALL,PROMPT_VARIANT=skill_first,TAG=sentence_all18_300k_prompt_v3,CONDITION=agent_plus_policy_pretrain_prompt_v3 ...
#   sbatch --export=ALL,PROMPT_VARIANT=skill_v4,TAG=sentence_all18_300k_prompt_v4,CONDITION=agent_plus_policy_pretrain_prompt_v4 ...
# SKILL_HOME=1: run_skill homes the arm to the task's demo frame-0 pose before the policy's first chunk
# (policy/homing.py via $RUA_SKILL_HOME, docs/hexashell_changes.md 2e); default 0, behaviour unchanged. Own TAG:
#   sbatch --export=ALL,PROMPT_VARIANT=skill_first,SKILL_HOME=1,TAG=sentence_all18_300k_prompt_v3_home,CONDITION=agent_plus_policy_pretrain_prompt_v3_home ...
# CPU mode (HX_DEVICE=cpu, set by hexashell_bench_agent_plus_policy_cpu.sh, which carries CPU #SBATCH lines): no GPU,
# SAM 3 on the CPU (setup/patches/hexashell_sam3_cpu.patch, SAM3_DEVICE=cpu), MuJoCo on Mesa's software EGL, a
# SAM 3 port of its own per job (HEXASHELL_SAM3_URL), so several CPU jobs can share a node. YCRC cancelled the GPU
# job 35061326 at 0% GPU use (the GPU only hosted SAM 3, idle while the agent waits on the hosted model).
#   sbatch --export=ALL,TASKS=OpenDrawer,SEEDS="1000 1001" policy/slurm/hexashell_bench_agent_plus_policy_cpu.sh
#SBATCH --partition=gpu
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --job-name=hx_agent_policy
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/hx_agent_policy_%j.log
set -uo pipefail
PROJ=/nfs/roberts/project/pi_dr877/ak3288
REPO=$PROJ/apollo-lab/rua-harness
HX=$PROJ/apollo-lab/HexaShell_bench
CKPT=${CKPT:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
TAG=${TAG:-sentence_all18_300k}
PROMPT_VARIANT=${PROMPT_VARIANT:-skill}
SKILL_HOME=${SKILL_HOME:-0}
SPLIT=${SPLIT:-pretrain}
case $SPLIT in pretrain|target) ;; *) echo "SPLIT is pretrain or target, not $SPLIT"; exit 2 ;; esac
CONDITION=${CONDITION:-agent_plus_policy_hexashell_${SPLIT}_${TAG}}
TASKS=${TASKS:-OpenDrawer PickPlaceCounterToCabinet TurnOnMicrowave}
SEEDS=${SEEDS:-$(seq 1000 1009)}
HX_DEVICE=${HX_DEVICE:-gpu}
if [ "$HX_DEVICE" = cpu ]; then
    SELF=$REPO/policy/slurm/hexashell_bench_agent_plus_policy_cpu.sh
    SAM3_PORT=$(( 18400 + ${SLURM_JOB_ID:-$$} % 1000 ))
else
    SELF=$REPO/policy/slurm/hexashell_bench_agent_plus_policy.sh
    SAM3_PORT=18300
fi
cd "$HX"
module reset
module load ycrc-llm
export ROOT=${ROOT:-$PROJ/apollo-lab}
# shellcheck disable=SC1091
source "$REPO/policy/slurm/llm_slots.sh"
llm_slot_hold
export HEXASHELL_ENV=$REPO/setup/hexashell_bench_env.sh
# shellcheck disable=SC1091
source "$HEXASHELL_ENV"
export HEXASHELL_API_BASE="${OPENAI_BASE_URL:?module load ycrc-llm did not set OPENAI_BASE_URL}"
export HEXASHELL_MODEL="Qwen3.8-Flash-Next"
export HEXASHELL_ROBOCASA_SPLIT=$SPLIT
unset HEXASHELL_RUN_SKILL   # William's stub switch: not used, his stub patch is not applied here

key="$HOME/.config/hexashell/api-key"
if [ -e "$key" ]; then
    mv "$key" "$key.bak.$(date +%s)"
    echo "moved $key aside so the key from ycrc-llm is the one HexaShell reads"
fi

bash "$REPO/setup/patches/apply_hexashell_bench.sh" "$HX" || exit 1
OUT=results/agent_plus_policy_$SPLIT/$TAG
mkdir -p "$OUT/dumps" logs
sha="$(git rev-parse --short HEAD)"
git diff --quiet || sha="${sha}-dirty"
printf '%s rua-harness %s\n' "$sha" "$(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)" > "$OUT/code_commit.txt"

echo "=== $(date '+%F %T') host=$(hostname) job=${SLURM_JOB_ID:-local}"
echo "device=$HX_DEVICE sam3_port=$SAM3_PORT cpu=$(lscpu | sed -n 's/^Model name: *//p' | head -1) nproc=$(nproc)"
echo "model=$HEXASHELL_MODEL api_base=$HEXASHELL_API_BASE split=$SPLIT commit=$sha ckpt=$CKPT prompt_variant=$PROMPT_VARIANT skill_home=$SKILL_HOME tasks=$TASKS seeds=$(echo $SEEDS)"
if [ "$HX_DEVICE" = cpu ]; then
    GPU=""
    export HEXASHELL_SAM3_URL=http://127.0.0.1:$SAM3_PORT
    # day nodes have no GPU: MUJOCO_GL=egl (bench-env.sh) renders through Mesa's llvmpipe. scavenge can place a CPU
    # job on a GPU node, where NVIDIA's EGL fails with no GPU allocated: force Mesa's EGL there, as
    # pointer_eval_array.sbatch does.
    if [ -e /dev/nvidia0 ] && [ -e /usr/share/glvnd/egl_vendor.d/50_mesa.json ]; then
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
        export MUJOCO_EGL_DEVICE_ID=$(MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "$HEXASHELL_ROBOCASA_PYTHON" -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
        echo "GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
    fi
else
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    GPU="$(nvidia-smi --query-gpu=index --format=csv,noheader | head -n 1 | tr -d ' ')"
fi
echo "gpu_index=$GPU"

# The endpoint went down on Nov 29 (502 "upstream unavailable") and each episode then ended at step 0 with
# end=gateway_error, which the skip test below would count as done. So: wait for the endpoint before each
# episode (a /models request, no tokens), and move a gateway_error record aside (not deleted). If it is down
# at the start, or for 30 min mid-run, the job submits a copy of itself to start in 30 min and exits, so no GPU
# waits idle (at most REQUEUE_MAX copies in a row).
endpoint_up() {
    local out
    out=$(curl -s -m 20 -H "Authorization: Bearer ${OPENAI_API_KEY:-}" "$HEXASHELL_API_BASE/models")
    [ -n "$out" ] && ! grep -q '"error"' <<< "$out"
}
wait_endpoint() {
    local i
    for i in $(seq 6); do
        endpoint_up && return 0
        echo "=== $(date '+%F %T') endpoint down, retry in 5 min ($i/6)"
        sleep 300
    done
    return 1
}

requeue_self() {
    local n=$(( ${REQUEUES:-0} + 1 ))
    if [ "$n" -gt "${REQUEUE_MAX:-48}" ]; then echo "=== $(date '+%F %T') endpoint still down after $n tries, giving up"; return; fi
    sbatch --begin=now+30minutes --time=24:00:00 --job-name="${SLURM_JOB_NAME:-hx_agent_policy}" \
        --export=ALL,REQUEUES=$n,CKPT="$CKPT",TAG="$TAG",PROMPT_VARIANT="$PROMPT_VARIANT",CONDITION="$CONDITION",SKILL_HOME="$SKILL_HOME",SPLIT="$SPLIT",TASKS="$TASKS",SEEDS="$(echo $SEEDS)" \
        "$SELF"
    echo "=== $(date '+%F %T') endpoint down: submitted a copy for 30 min from now (try $n)"
}
if ! endpoint_up; then requeue_self; exit 0; fi

# our policy, CPU, in the dem env
SOCK=/tmp/rua_policy_${SLURM_JOB_ID:-$$}.sock
( module load miniconda >/dev/null 2>&1; export PYTHONPATH=$REPO CUDA_VISIBLE_DEVICES=
  exec $PROJ/envs/dem/bin/python -m policy.hexashell_tool.service --ckpt "$CKPT" --socket "$SOCK" --device cpu ) \
    > "$OUT/service_${SLURM_JOB_ID:-local}.log" 2>&1 &
SVC=$!
cleanup() { bash scripts/sam3_service.sh stop "$SAM3_PORT" || true; kill $SVC 2>/dev/null; rm -f "$SOCK"; llm_slots_cleanup; }
trap cleanup EXIT
for _ in $(seq 300); do [ -S "$SOCK" ] && break; sleep 1; done
[ -S "$SOCK" ] || { echo "policy service did not start"; cat "$OUT"/service_*.log; exit 1; }
export RUA_HARNESS=$REPO RUA_POLICY_SOCKET=$SOCK RUA_PROMPT_VARIANT=$PROMPT_VARIANT RUA_SKILL_HOME=$SKILL_HOME
ENVF=$OUT/bench-env_${SLURM_JOB_ID:-local}.sh
cp "$HEXASHELL_ROBOCASA_ENV" "$ENVF"
{ echo "export RUA_HARNESS=$REPO"; echo "export RUA_POLICY_SOCKET=$SOCK"; echo "export RUA_SKILL_DUMP=$OUT/dumps"; echo "export RUA_PROMPT_VARIANT=$PROMPT_VARIANT"; echo "export RUA_SKILL_HOME=$SKILL_HOME"; } >> "$ENVF"
export HEXASHELL_ROBOCASA_ENV=$(cd "$(dirname "$ENVF")" && pwd)/$(basename "$ENVF")

if [ "$HX_DEVICE" = cpu ]; then
    # sam3_service.sh needs a number for CUDA_VISIBLE_DEVICES; SAM3_DEVICE=cpu keeps the server off CUDA anyway
    SAM3_THREADS=${SAM3_THREADS:-$(( $(nproc) / 2 ))}
    echo "SAM 3 on CPU, $SAM3_THREADS threads (the GPU index 0 in sam3_service.sh's log is unused)"
    SAM3_DEVICE=cpu SAM3_THREADS=$SAM3_THREADS bash scripts/sam3_service.sh start 0 "$SAM3_PORT" || exit 1
else
    bash scripts/sam3_service.sh start "$GPU" "$SAM3_PORT"
fi
bash scripts/sam3_service.sh status "$SAM3_PORT"
if [ -n "${SAM3_LATENCY:-}" ]; then
    "$HEXASHELL_PYTHON" "$REPO/scripts/sam3_latency.py" --url "http://127.0.0.1:$SAM3_PORT" --hx "$HX" \
        --frames "$SAM3_LATENCY" | tee "$OUT/sam3_latency_${HX_DEVICE}_${SLURM_JOB_ID:-local}.txt"
fi

run_one() {
    local task=$1 seed=$2
    if compgen -G "$OUT/${task}_s${seed}-*/result.json" > /dev/null; then
        echo "=== $(date '+%F %T') skip $task seed $seed"
        return 0
    fi
    wait_endpoint || { echo "=== $(date '+%F %T') endpoint down for 30 min, stopping"; return 2; }
    echo "=== $(date '+%F %T') start $task seed $seed"
    if "$HEXASHELL_PYTHON" -m hexashell.benches.run \
        --bench robocasa --task "$task" --seed "$seed" --split "$SPLIT" ${GPU:+--egl "$GPU"} \
        --python "$HEXASHELL_ROBOCASA_PYTHON" --env-file "$HEXASHELL_ROBOCASA_ENV" --out "$OUT"
    then
        echo "=== $(date '+%F %T') done $task seed $seed"
    else
        echo "=== $(date '+%F %T') FAILED $task seed $seed (continuing)"
    fi
    local rec
    for rec in "$OUT/${task}_s${seed}"-*/; do
        if grep -q '"end": "gateway_error"' "$rec/result.json" 2>/dev/null; then
            mkdir -p "$OUT/invalid_gateway_error"
            mv "$rec" "$OUT/invalid_gateway_error/"
            echo "=== $(date '+%F %T') gateway_error: moved $rec aside"
        fi
    done
}

for task in $TASKS; do
    for seed in $SEEDS; do
        run_one "$task" "$seed"; [ $? -eq 2 ] && { requeue_self; break 2; }
    done
done

"$HEXASHELL_PYTHON" "$REPO/scripts/william/records_to_csv.py" \
    --records "$OUT" --commit-file "$OUT/code_commit.txt" \
    --out "$REPO/results/$(date +%F)_${CONDITION}.csv"
echo "=== $(date '+%F %T') finished"
