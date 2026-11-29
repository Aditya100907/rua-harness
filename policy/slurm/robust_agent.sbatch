#!/bin/bash
# Robust agent ablation (policy/commander/robust_agent.py) on CPU: Flash-Next via ycrc-llm, policy on CPU.
# One job per condition; units of (task, 5 scenes) run P at a time; each unit resumes from its own shard CSV.
#   COND=plan_verify_retry sbatch -p scavenge --requeue policy/slurm/robust_agent.sbatch
# Env: COND (base | plan | plan_verify | plan_verify_retry | full), TASKS, EPISODES (20), PER (5), P (16),
#      CKPT (18-task sentence 300k), NOTE (robust_<COND>), EXTRA (more robust_agent.py flags).
# Output: results/<date>_agent_plus_policy_robust_<NOTE><MERGE_TAG>.csv; shards in results/parts/robust_<NOTE>/.
# Resume: a unit reruns only the episodes missing from its shard CSV or ending invalid_llm / llm_error; the merge
# keeps the last row per (task, episode) and drops invalid ones that were rerun.
#SBATCH --cpus-per-task=48
#SBATCH --mem=300G
#SBATCH --time=12:00:00
#SBATCH --job-name=robust_agent
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/robust_agent_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
COND=${COND:-base}
case $COND in
  base) FLAGS="--canon" ;;
  base_nocanon) FLAGS="" ;;
  plan) FLAGS="--canon --plan" ;;
  plan_verify) FLAGS="--canon --plan --verify" ;;
  plan_verify_retry) FLAGS="--canon --plan --verify --retries 2" ;;
  full) FLAGS="--canon --plan --verify --retries 2 --recover --final-check" ;;
  *) echo "unknown COND $COND"; exit 1 ;;
esac
TASKS=${TASKS:-"StackBowlsCabinet KettleBoiling WashLettuce DeliverStraw PrepareCoffee PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave"}
EPISODES=${EPISODES:-20}; PER=${PER:-5}; P=${P:-16}; NOTE=${NOTE:-robust_$COND}
CKPT=${CKPT:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3} MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES= MUJOCO_EGL_DEVICE_ID=0
if nvidia-smi -L > /dev/null 2>&1; then    # scavenge may land on a GPU node with no GPU of ours: software EGL
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
  echo "== GPU node: software EGL device $MUJOCO_EGL_DEVICE_ID"
fi
module load ycrc-llm >/dev/null 2>&1
source $REPO/policy/slurm/llm_slots.sh      # at most $LLM_SLOTS requests in flight across all our jobs (default 4)
for i in $(seq 1 36); do      # the hosted endpoint has gone down for hours (Nov 29): wait up to 3 h
  curl -s -m 60 -o /dev/null -w '%{http_code}' $OPENAI_BASE_URL/models -H "Authorization: Bearer $OPENAI_API_KEY" | grep -q 200 && break
  echo "$(date '+%T') endpoint not answering, retry in 5 min"; sleep 300
done
D=$REPO/results/parts/robust_${NOTE}; mkdir -p $D
echo "cond $COND flags '$FLAGS' note $NOTE ckpt $CKPT on $(hostname), P=$P"
units=()
for t in $TASKS; do for a in $(seq 0 $PER $((EPISODES-1))); do units+=("$t|$a"); done; done
run_unit() {
  IFS='|' read -r t a <<< "$1"
  n=$(( a + PER > EPISODES ? EPISODES - a : PER ))
  python -m policy.commander.robust_agent --ckpt $CKPT --tasks $t --start $a --episodes $n \
    --url "$OPENAI_BASE_URL" --model Qwen3.8-Flash-Next --api-key-env OPENAI_API_KEY --no-schema \
    --reasoning-effort high --max-tokens 8000 --wall-limit 3600 $FLAGS ${EXTRA:-} --condition $COND --note $NOTE \
    --out $D/${t}_$a.csv --epdir $ROOT/runs/robust_agent/$NOTE >> $D/${t}_$a.log 2>&1
  echo "$(date '+%T') done $t $a exit $?"
}
export -f run_unit; export LLM_SLOTS_DIR LLM_SLOTS CKPT PER EPISODES FLAGS EXTRA COND NOTE D ROOT
printf '%s\n' "${units[@]}" | xargs -P $P -I{} bash -c 'run_unit "$@"' _ {}
python - <<PY
import csv, glob
last = {}
for f in sorted(glob.glob("$D/*.csv")):
    for r in csv.DictReader(open(f)):
        k = (r["task"], int(r["episode"]))
        bad = r["agent_status"].startswith(("invalid_llm", "llm_error"))
        if not bad or k not in last:   # a valid row replaces an earlier one; an invalid one never replaces
            last[k] = r
rows = sorted(last.values(), key=lambda r: (r["task"], int(r["episode"])))
bad = sum(r["agent_status"].startswith(("invalid_llm", "llm_error")) for r in rows)
out = "$REPO/results/$(date +%F)_agent_plus_policy_robust_${NOTE}${MERGE_TAG:-}.csv"
if rows:
    cols = max((list(r) for r in rows), key=len)
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=cols, restval="")
    w.writeheader(); w.writerows(rows)
print("EVAL_DONE", "$NOTE", sum(int(r["success"]) for r in rows), "/", len(rows), "invalid_llm", bad, out)
PY
