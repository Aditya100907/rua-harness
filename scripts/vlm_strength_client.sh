#!/bin/bash
# Agent-strength batch (docs/vlm_commander.md, "Agent strength"): every (config, task) of one commander, run as
# a pool of P episode processes on this job's CPUs. Runs inside a vLLM server job (CLIENT_CMD, so the GPU never
# sits idle waiting for CPU clients) or as a CPU job against Yale's hosted endpoint (ENDPOINT=ycrc).
#   CLIENT_CMD="AGENT=qwen3vl8b P=12 bash $REPO/scripts/vlm_strength_client.sh" sbatch ... policy/slurm/vlm_server.sbatch
#   ENDPOINT=ycrc AGENT=flash P=16 sbatch -p day -c 32 --wrap "bash scripts/vlm_strength_client.sh"
# Env: CONFIGS (space-separated "ckpt[:tag...]", tags snap, canon (--canonicalize), ptr (--pointer $POINTER)), TASKS, EPISODES (20, seeds 1000+), SHARDS (4 per config and task),
# P (parallel processes), AGENT (note prefix), MODEL_ID, ARGS (more open_model.py flags for every run),
# URL (set by vlm_server.sbatch; for ycrc, $OPENAI_BASE_URL), WAIT_UP_MIN (ycrc: minutes to wait for the endpoint).
# Output per (config, task): results/<date>_agent_plus_policy_vlm_<note>_<task>.csv, note = <AGENT>_<run>_<step>[_<tag>...].
# POINTER: pointing model checkpoint for the ptr tag (default $PROJ/checkpoints/pointer_v1/pointer.pt).
# Resume: a shard whose CSV already has all its rows is skipped.
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
cd $REPO
C=$PROJ/checkpoints
CONFIGS=${CONFIGS:-"$C/fs_mse_sentence/ckpt_0020000.pt $C/fsc_points_2d_p2/ckpt_0020000.pt $C/fsc_points_2d_p2/ckpt_0020000.pt:snap $C/tw_points_2d/ckpt_0020000.pt $C/tw_points_2d/ckpt_0020000.pt:snap"}
TASKS=${TASKS:-"PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave"}
EPISODES=${EPISODES:-20}; SHARDS=${SHARDS:-4}; P=${P:-12}; AGENT=${AGENT:-qwen3vl8b}
# policy on CPU (the GPU belongs to vLLM). An empty CUDA_VISIBLE_DEVICES alone breaks robosuite's EGL device
# choice (int("")), so name the EGL device explicitly: device 0, the same one robosuite picks when nothing is set.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= MUJOCO_EGL_DEVICE_ID=0
# On a GPU node, EGL device 0 is an NVIDIA card (maybe not even ours): 12 renderers took about 11 GB there and
# vLLM ran out of memory (job 35035877, Nov 29). Hide NVIDIA's EGL vendor and use mesa's software device, the
# last one in its list (the same software rendering the day CPU nodes use).
if nvidia-smi -L > /dev/null 2>&1; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "== GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
EP_ARGS=(--url "$URL" --model-id "${MODEL_ID:-}")
if [ "${ENDPOINT:-self}" = ycrc ]; then
  module load ycrc-llm >/dev/null 2>&1; source $REPO/policy/slurm/llm_slots.sh
  URL=$OPENAI_BASE_URL
  EP_ARGS=(--url "$URL" --model "${MODEL:-Qwen3.8-Flash-Next}" --model-id "${MODEL_ID:-Qwen3.8-Flash-Next (ycrc-llm)}"
           --api-key-env OPENAI_API_KEY --endpoint ycrc)
  for i in $(seq 1 $(( ${WAIT_UP_MIN:-240} / 5 ))); do
    r=$(curl -s --max-time 30 -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" "$URL/chat/completions" \
        -d "{\"model\":\"${MODEL:-Qwen3.8-Flash-Next}\",\"max_tokens\":5,\"messages\":[{\"role\":\"user\",\"content\":\"Say ok.\"}]}")
    echo "$(date '+%T') endpoint probe: ${r:0:160}"
    echo "$r" | grep -q '"choices"' && break
    sleep 300
  done
  echo "$r" | grep -q '"choices"' || { echo "ycrc endpoint not up after ${WAIT_UP_MIN:-240} min"; exit 1; }
fi
echo "== $(date '+%F %T') agent $AGENT url $URL P $P on $(hostname)"
units=(); later=()   # checkpoints still training go last; their units wait for the file (WAIT_CKPT_MIN)
for cfg in $CONFIGS; do
  ck=${cfg%%:*}; tags=""; [ "$cfg" != "$ck" ] && tags=${cfg#*:}
  run=$(basename $(dirname $ck)); step=$(basename $ck .pt | sed 's/ckpt_0*//')
  note=${AGENT}_${run}_${step}; flags=""
  for tag in ${tags//:/ }; do
    note=${note}_$tag
    case $tag in
      snap) flags="$flags --snap" ;;
      canon) flags="$flags --canonicalize" ;;
      ptr) flags="$flags --pointer ${POINTER:-$PROJ/checkpoints/pointer_v1/pointer.pt}" ;;
      *) echo "unknown tag $tag"; exit 1 ;;
    esac
  done
  snap=$flags
  for t in $TASKS; do
    for s in $(seq 0 $((SHARDS-1))); do
      if [ -f "$ck" ]; then units+=("$ck|$snap|$t|$s|$note"); else later+=("$ck|$snap|$t|$s|$note"); fi
    done
  done
done
[ ${#later[@]} -gt 0 ] && echo "== ${#later[@]} units wait for a checkpoint still training"
units+=("${later[@]}")
echo "== ${#units[@]} units"
run_unit() {
  IFS='|' read -r ck snap t s note <<< "$1"
  for i in $(seq 1 ${WAIT_CKPT_MIN:-150}); do [ -f "$ck" ] && break; sleep 60; done
  [ -f "$ck" ] || { echo "missing checkpoint $ck, unit skipped"; return; }
  sleep 20   # the trainer may still be writing the file
  d=$REPO/results/parts/vlm_${note}_${t}; mkdir -p $d
  want=$(python -c "print(len(range($s, $EPISODES, $SHARDS)))")
  have=$( [ -f $d/shard$s.csv ] && echo $(( $(wc -l < $d/shard$s.csv) - 1 )) || echo 0 )
  [ "$have" -ge "$want" ] && { echo "skip $note $t shard $s ($have rows)"; return; }
  rm -f $d/shard$s.csv
  python -m policy.commander.open_model --ckpt $ck --tasks $t --episodes $EPISODES --shard $s --nshards $SHARDS \
    "${EP_ARGS[@]}" --note $note --out $d/shard$s.csv $snap ${ARGS:-} > $d/shard$s.log 2>&1
  echo "$(date '+%T') done $note $t shard $s exit $?"
}
export -f run_unit; export EPISODES SHARDS REPO ARGS
export EP_ARGS_STR="$(printf '%q ' "${EP_ARGS[@]}")"
run_unit_wrap() { eval "EP_ARGS=($EP_ARGS_STR)"; run_unit "$1"; }
export -f run_unit_wrap
printf '%s\n' "${units[@]}" | xargs -P $P -I{} bash -c 'run_unit_wrap "$@"' _ {}
# merge per (note, task)
python - <<PY
import csv, glob, os, datetime
seen = {}
for u in """$(printf '%s\n' "${units[@]}")""".splitlines():   # flags hold spaces: one unit per line
    if not u.strip():
        continue
    ck, snap, t, s, note = u.split("|")
    seen[(note, t)] = 1
for note, t in seen:
    d = f"$REPO/results/parts/vlm_{note}_{t}"
    rows = []
    for f in sorted(glob.glob(d + "/shard*.csv")):
        rows += list(csv.DictReader(open(f)))
    rows = sorted({(r["task"], r["episode"]): r for r in rows}.values(), key=lambda r: int(r["episode"]))
    if not rows:
        print("NO ROWS", note, t); continue
    out = f"$REPO/results/{datetime.date.today()}_agent_plus_policy_vlm_{note}_{t}.csv"
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("VLM_DONE", note, t, sum(int(r["success"]) for r in rows), "/", len(rows), out)
PY
