#!/bin/bash
# CPU version of hexashell_bench_agent_plus_policy.sh (same job, same options): no GPU, SAM 3 on the CPU,
# MuJoCo on Mesa's software EGL. YCRC cancels GPU jobs at 0% use, and in this job the GPU only hosted SAM 3,
# idle while the agent waits on the hosted model. Same SAM 3 weights; slower segment calls (docs/hexashell_changes.md).
#   sbatch --export=ALL,PROMPT_VARIANT=skill_v4,TAG=...,CONDITION=...,TASKS=OpenDrawer,SEEDS="1000 1001" \
#       policy/slurm/hexashell_bench_agent_plus_policy_cpu.sh
# Day backed up: add -p scavenge on the sbatch line (scavenge jobs can be preempted; a cut-off episode has no
# result.json and is rerun by the next job).
# Cascade Lake nodes (Xeon 8268, no bf16 hardware) are too slow for SAM 3: picture encodes took 23 to 50 s there
# (job 35069559), above HexaShell's 30 s client timeout. So only newer CPUs (encode 1.5 to 3 s).
#SBATCH --partition=day
#SBATCH --constraint=cpugen:emeraldrapids|cpugen:turin|cpugen:sapphirerapids
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --job-name=hx_agent_policy_cpu
#SBATCH --output=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/logs/hx_agent_policy_cpu_%j.log
export HX_DEVICE=cpu
exec bash /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/hexashell_bench_agent_plus_policy.sh
