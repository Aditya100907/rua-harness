# Sourced after `module load ycrc-llm` by every job that calls Yale's shared endpoint (docs/vlm_commander.md,
# "Sharing Yale's endpoint"). At most $LLM_SLOTS requests in flight across all our jobs (default 4).
#  - Python clients (open_model.Chat, used by open_model, composite_agent, robust_agent, unsure) read
#    LLM_SLOTS_DIR / LLM_SLOTS and hold a slot per HTTP request.
#  - Clients we cannot wrap per request (HexaShell) call llm_slot_hold: one slot for the whole job, kept
#    fresh by a background heartbeat.
# On exit the trap removes any slot this job still owns (a killed process; stale slots are also broken
# after 15 min by the next client).
export LLM_SLOTS_DIR=${LLM_SLOTS_DIR:-$ROOT/runs/ycrc_slots} LLM_SLOTS=${LLM_SLOTS:-4}
mkdir -p "$LLM_SLOTS_DIR"
llm_slots_cleanup() {
  [ -n "${LLM_HB_PID:-}" ] && kill "$LLM_HB_PID" 2>/dev/null
  local j=${SLURM_JOB_ID:-none}
  for o in "$LLM_SLOTS_DIR"/slot*/owner; do
    [ -f "$o" ] && grep -q " job=$j " "$o" && rm -rf "$(dirname "$o")"
  done
  return 0
}
trap llm_slots_cleanup EXIT
llm_slot_hold() {     # block until a slot is free, hold it until the job ends
  while :; do
    for i in $(shuf -i 0-$((LLM_SLOTS-1))); do
      s=$LLM_SLOTS_DIR/slot$i
      if mkdir "$s" 2>/dev/null; then
        echo "job$$ host=$(hostname) pid=$$ job=${SLURM_JOB_ID:-} t=$(date '+%F %T') whole-job" > "$s/owner"
        ( while sleep 60; do touch "$s/owner"; done ) & LLM_HB_PID=$!
        echo "$(date '+%T') holding LLM slot $s"; return 0
      fi
      o=$s/owner   # break a stale slot (owner untouched for 15 min)
      if [ -n "$(find "$o" -mmin +15 2>/dev/null)" ]; then mv "$s" "$s.stale.$$" 2>/dev/null && rm -rf "$s.stale.$$"; fi
    done
    sleep $((5 + RANDOM % 10))
  done
}
