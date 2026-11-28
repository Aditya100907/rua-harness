#!/bin/bash
# Where do policy/eval.py and run_skill inside HexaShell diverge on one seed? Per-chunk traces of
# (1) policy/eval.py's loop, (2) HexaShell's CasaSim imported into our env, (3) real HexaShell + run_skill.
#   sbatch --export=ALL,CMD="bash $REPO/policy/slurm/hexashell_trace_check.sh" policy/slurm/cpu_job.sbatch
set -uo pipefail
HX=$PROJ/apollo-lab/HexaShell
HPY=$PROJ/envs/hexashell-robocasa/bin/python
CKPT=${CKPT:-$PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt}
TASK=${TASK:-OpenDrawer}; SEED=${SEED:-1000}
OUT=${OUT:-$ROOT/runs/hexashell_trace/${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
C="python -m policy.hexashell_run_skill_check"
$C trace-ours --ckpt "$CKPT" --task "$TASK" --seed "$SEED" --side eval --out "$OUT/eval.jsonl"
$C trace-ours --ckpt "$CKPT" --task "$TASK" --seed "$SEED" --side casa --hexashell "$HX" --out "$OUT/casa_in_dem.jsonl"
SOCK=/tmp/rua_trace_${SLURM_JOB_ID:-$$}.sock
python -m policy.hexashell_tool.service --ckpt "$CKPT" --socket "$SOCK" --device cpu > "$OUT/service.log" 2>&1 &
SVC=$!; trap 'kill $SVC 2>/dev/null; rm -f "$SOCK"' EXIT
for _ in $(seq 300); do [ -S "$SOCK" ] && break; sleep 1; done
ENVF=$OUT/bench-env.sh
cp "$PROJ/envs/hexashell-robocasa/bench-env.sh" "$ENVF"
{ echo "export RUA_HARNESS=$REPO"; echo "export RUA_POLICY_SOCKET=$SOCK"; echo "export RUA_SKILL_TRACE=$OUT/hexa.jsonl"; } >> "$ENVF"
printf '# %%%%\nt = robot.task\nfor _ in range(3):\n    print(robot.run_skill("open", object="drawer", instruction=t.instruction, max_seconds=30))\n' > "$OUT/full.py"
( set -a; source "$ENVF"; set +a; cd "$HX"
  "$HPY" -m hexashell.benches.run --bench robocasa --split target --task "$TASK" --seed "$SEED" --python "$HPY" \
      --env-file "$ENVF" --out "$OUT/hexa" --set script="$OUT/full.py" --set sam3_url= 2>&1 | tail -1 )
echo "=== eval vs casa_in_dem"; $C compare-traces "$OUT/eval.jsonl" "$OUT/casa_in_dem.jsonl"
echo "=== eval vs hexa"; $C compare-traces "$OUT/eval.jsonl" "$OUT/hexa.jsonl"
echo "=== casa_in_dem vs hexa"; $C compare-traces "$OUT/casa_in_dem.jsonl" "$OUT/hexa.jsonl"
