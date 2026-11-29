#!/bin/bash
# Clean timing probe (docs/timed_eval.md): one episode at a time, one process, 8 dedicated CPUs, policy on CPU.
#   sbatch policy/slurm/timed_probe.sh
# 1. policy alone (policy/eval.py): all18 sentence 300k and fsc_points_2d_p2 20k, 3 smoke tasks x seeds 1000-1002.
# 2. full system (scripts/timed_probe.py, Flash-Next on Yale's free endpoint): p2 canonical + pointer and the
#    canonical sentence, 3 smoke tasks x seeds 1000-1001. 12 agent episodes, about 30 LLM calls in all, $0.
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=timed_probe
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/timed_probe_%j.out
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
cd $REPO
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= MUJOCO_EGL_DEVICE_ID=0
C=$PROJ/checkpoints
D=$(date +%F)
echo "== $(date '+%F %T') $(hostname) $(nproc) CPUs"
for spec in "fs_mse_sentence_all18/ckpt_0300000.pt:all18_300k" "fsc_points_2d_p2/ckpt_0020000.pt:p2_20k"; do
  ck=${spec%%:*}; tag=${spec#*:}
  python -m policy.eval --ckpt $C/$ck --tasks OpenDrawer PickPlaceCounterToCabinet TurnOnMicrowave \
    --episodes 3 --seed0 1000 --video 0 --device cpu --note timed_probe_$tag \
    --out results/${D}_timed_probe_policy_only_${tag}.csv
done
module load ycrc-llm >/dev/null 2>&1; source $REPO/policy/slurm/llm_slots.sh
r=$(curl -s --max-time 30 -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  "$OPENAI_BASE_URL/chat/completions" -d '{"model":"Qwen3.8-Flash-Next","max_tokens":5,"messages":[{"role":"user","content":"Say ok."}]}')
echo "endpoint probe: ${r:0:160}"
echo "$r" | grep -q '"choices"' || { echo "endpoint down; agent part skipped"; exit 0; }
EP=(--url "$OPENAI_BASE_URL" --model Qwen3.8-Flash-Next --api-key-env OPENAI_API_KEY)
python scripts/timed_probe.py --ckpt $C/fsc_points_2d_p2/ckpt_0020000.pt --canonicalize \
  --pointer $C/pointer_v1/pointer.pt --seeds 1000 1001 "${EP[@]}" --note full_system_p2
python scripts/timed_probe.py --ckpt $C/fs_mse_sentence/ckpt_0020000.pt --canonicalize \
  --seeds 1000 1001 "${EP[@]}" --note full_system_sentence
echo "== done $(date '+%F %T')"
