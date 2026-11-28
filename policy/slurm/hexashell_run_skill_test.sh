#!/bin/bash
# run_skill inside HexaShell's RoboCasa port, scripted (no LLM), and the policy alone on the same seeds.
# CPU node (the policy runs on CPU in our policy service):
#   sbatch --time=04:00:00 --export=ALL,CMD="bash $REPO/policy/slurm/hexashell_run_skill_test.sh" policy/slurm/cpu_job.sbatch
# Needs setup/setup_hexashell_bouchet.sh hexashell and setup/patches/apply_hexashell_run_skill.sh.
# docs/system_benchmark.md says what this checks.
set -uo pipefail
HX=$PROJ/apollo-lab/HexaShell
HPY=$PROJ/envs/hexashell-robocasa/bin/python
CKPT=${CKPT:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
TASK=${TASK:-OpenDrawer}
SEED1=${SEED1:-1000}
SEEDS=${SEEDS:-$(seq 1000 1009)}
OUT=${OUT:-$ROOT/runs/hexashell_run_skill/${SLURM_JOB_ID:-local}}
mkdir -p "$OUT/dumps"
SOCK=/tmp/rua_policy_${SLURM_JOB_ID:-$$}.sock    # AF_UNIX paths must be short
bash "$REPO/setup/patches/apply_hexashell_run_skill.sh" "$HX"
git -C "$HX" diff --stat > "$OUT/hexashell_diffstat.txt"

python -m policy.hexashell_tool.service --ckpt "$CKPT" --socket "$SOCK" --device cpu > "$OUT/service.log" 2>&1 &
SVC=$!
trap 'kill $SVC 2>/dev/null; rm -f "$SOCK"' EXIT
for _ in $(seq 300); do [ -S "$SOCK" ] && break; sleep 1; done
[ -S "$SOCK" ] || { echo "policy service did not start"; cat "$OUT/service.log"; exit 1; }

ENVF=$OUT/bench-env.sh
cp "$PROJ/envs/hexashell-robocasa/bench-env.sh" "$ENVF"
{ echo "export RUA_HARNESS=$REPO"; echo "export RUA_POLICY_SOCKET=$SOCK"; echo "export RUA_SKILL_DUMP=$OUT/dumps"; } >> "$ENVF"

# one call, as an agent would make it (the sentence checkpoint reads the task's own instruction)
cat > "$OUT/once.py" <<'EOF'
# %%
t = robot.task
print(t)
r = robot.run_skill("open", object="drawer", instruction=t.instruction, max_seconds=30)
print(r)
EOF
# the whole horizon (750 steps): 600 + the 150 left, to compare with policy/eval.py's 750-step episodes
cat > "$OUT/full.py" <<'EOF'
# %%
t = robot.task
for _ in range(3):
    r = robot.run_skill("open", object="drawer", instruction=t.instruction, max_seconds=30)
    print(r)
EOF

hexa() {   # hexa <script> <seed> <outdir>
    ( set -a; source "$ENVF"; set +a; cd "$HX"
      "$HPY" -m hexashell.benches.run --bench robocasa --split target --task "$TASK" --seed "$2" --python "$HPY" \
          --env-file "$ENVF" --out "$3" --set script="$1" --set sam3_url= 2>&1 | tail -1 )
}

echo "=== single scripted call: $TASK seed $SEED1"
hexa "$OUT/once.py" "$SEED1" "$OUT/once" | tee "$OUT/once_run.jsonl"

echo "=== policy alone (policy/eval.py), seeds $(echo $SEEDS | head -c 40)..."
N=$(echo $SEEDS | wc -w); S0=$(echo $SEEDS | awk '{print $1}')
OURS=$REPO/results/$(date +%F)_policy_only_cpu_$(basename "$(dirname "$CKPT")")_${TASK}_s${S0}x${N}${NOTE:-}.csv
python -m policy.eval --ckpt "$CKPT" --tasks "$TASK" --episodes "$N" --seed0 "$S0" --device cpu --video 0 \
    --out "$OURS" > "$OUT/policy_only.log" 2>&1
tail -2 "$OUT/policy_only.log"
python -m policy.hexashell_run_skill_check ours-first --ckpt "$CKPT" --task "$TASK" --seeds $SEEDS --out "$OUT/dumps"

echo "=== HexaShell + run_skill over the full horizon, same seeds"
: > "$OUT/full_runs.jsonl"
for s in $SEEDS; do hexa "$OUT/full.py" "$s" "$OUT/full" | tee -a "$OUT/full_runs.jsonl"; done

python -m policy.hexashell_run_skill_check summarize --runs "$OUT/once_run.jsonl" --dumps "$OUT/dumps" --ckpt "$CKPT" \
    --detail "$OUT/once_detail.csv"
python -m policy.hexashell_run_skill_check summarize --runs "$OUT/full_runs.jsonl" --ours "$OURS" \
    --dumps "$OUT/dumps" --ckpt "$CKPT" --detail "$OUT/full_detail.csv" \
    --out "$REPO/results/$(date +%F)_hexashell_scripted_run_skill_${TASK}${NOTE:-}.csv"
