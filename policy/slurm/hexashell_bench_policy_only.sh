#!/bin/bash
# Condition (b), policy alone, inside the benchmark HexaShell clone (William's setup: 0a2099b, RoboCasa b4684e6,
# split pretrain). No LLM: one scripted cell per episode calls robot.run_skill with the episode's own instruction,
# 30 s at a time (our interface's cap), until the episode ends (success or the horizon). Policy on CPU (float64
# chunks), as in (c). CPU node:
#   sbatch --time=06:00:00 --export=ALL,CKPT=...,TASK=OpenDrawer,SEEDS="1000 1001",TAG=sentence_all18_300k,CMD="bash $REPO/policy/slurm/hexashell_bench_policy_only.sh" policy/slurm/cpu_job.sbatch
# Records: $ROOT/runs/hexashell_bench/policy_only_<TAG>/ (pretrain) or policy_only_<SPLIT>_<TAG>/; CSV (William's
# records_to_csv.py format): results/<date>_policy_only_hexashell_<SPLIT>_<TAG>.csv. Skips a seed that already has
# a result.json. SPLIT=pretrain (default) or target (setup/patches/hexashell_target_split.patch).
# SKILL_HOME (default 0) goes to the bridge as $RUA_SKILL_HOME (docs/hexashell_changes.md 2e). Use SKILL_HOME=start
# to match an agent-plus-policy run with SKILL_HOME=1 whose first call is at step 0: the first call homes the arm
# (5 still steps plus a few motion steps), and the later 30 s calls go on from where the policy is, as eval.py does
# (SKILL_HOME=1 would re-home, and open the gripper, every 30 s).
set -uo pipefail
HX=$PROJ/apollo-lab/HexaShell_bench
source "$REPO/setup/hexashell_bench_env.sh"
HPY=$HEXASHELL_ROBOCASA_PYTHON
CKPT=${CKPT:?}; TASK=${TASK:?}; TAG=${TAG:?}
SEEDS=${SEEDS:-$(seq 1000 1009)}
SPLIT=${SPLIT:-pretrain}
SKILL_HOME=${SKILL_HOME:-0}
case $SPLIT in pretrain) OUT=$ROOT/runs/hexashell_bench/policy_only_$TAG ;;
               target) OUT=$ROOT/runs/hexashell_bench/policy_only_${SPLIT}_$TAG ;;
               *) echo "SPLIT is pretrain or target, not $SPLIT"; exit 2 ;; esac
echo "=== $(date '+%F %T') split=$SPLIT skill_home=$SKILL_HOME task=$TASK tag=$TAG ckpt=$CKPT seeds=$(echo $SEEDS)"
mkdir -p "$OUT/dumps" "$OUT/logs"
SOCK=/tmp/rua_policy_${SLURM_JOB_ID:-$$}.sock
bash "$REPO/setup/patches/apply_hexashell_bench.sh" "$HX" || exit 1
sha="$(git -C "$HX" rev-parse --short HEAD)"; git -C "$HX" diff --quiet || sha="${sha}-dirty"
printf '%s rua-harness %s\n' "$sha" "$(python -c "from policy import paths; print(paths.code_commit())")" > "$OUT/code_commit.txt"

python -m policy.hexashell_tool.service --ckpt "$CKPT" --socket "$SOCK" --device cpu > "$OUT/logs/service_${TASK}_${SLURM_JOB_ID:-$$}.log" 2>&1 &
SVC=$!
trap 'kill $SVC 2>/dev/null; rm -f "$SOCK"' EXIT
for _ in $(seq 300); do [ -S "$SOCK" ] && break; sleep 1; done
[ -S "$SOCK" ] || { echo "policy service did not start"; cat "$OUT"/logs/service_${TASK}_*.log; exit 1; }

ENVF=$OUT/bench-env_${TASK}_${SLURM_JOB_ID:-$$}.sh
cp "$HEXASHELL_ROBOCASA_ENV" "$ENVF"
{ echo "export RUA_HARNESS=$REPO"; echo "export RUA_POLICY_SOCKET=$SOCK"; echo "export RUA_SKILL_DUMP=$OUT/dumps"; echo "export RUA_SKILL_HOME=$SKILL_HOME"; } >> "$ENVF"

case $TASK in   # the sentence checkpoints read only the instruction; the fields just pass validation
    OpenDrawer) FIELDS='"open", object="drawer"' ;;
    PickPlaceCounterToCabinet) FIELDS='"pick_place", object="object", target="cabinet"' ;;
    TurnOnMicrowave) FIELDS='"press", object="microwave start button"' ;;
    *) echo "no fields for $TASK"; exit 2 ;;
esac
SCRIPT=$OUT/script_$TASK.py
cat > "$SCRIPT" <<PYEOF
# %%
t = robot.task
while True:
    r = robot.run_skill($FIELDS, instruction=t.instruction, max_seconds=30)
    print(r)
    if r.reason in ("success_check", "max_steps"):
        break
PYEOF

for s in $SEEDS; do
    if compgen -G "$OUT/${TASK}_s${s}-*/result.json" > /dev/null; then echo "=== skip $TASK $s"; continue; fi
    echo "=== $(date '+%F %T') start $TASK seed $s"
    ( set -a; source "$ENVF"; set +a; cd "$HX"
      "$HPY" -m hexashell.benches.run --bench robocasa --split "$SPLIT" --task "$TASK" --seed "$s" --python "$HPY" \
          --env-file "$ENVF" --out "$OUT" --set script="$SCRIPT" --set sam3_url= 2>&1 | tail -2 )
done
python "$REPO/scripts/william/records_to_csv.py" --records "$OUT" --commit-file "$OUT/code_commit.txt" \
    --out "$REPO/results/$(date +%F)_policy_only_hexashell_${SPLIT}_${TAG}.csv"
