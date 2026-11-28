# HEXASHELL_ENV for the benchmark clone (HexaShell's config/env.sh, which is git-ignored, kept here instead).
# Sourced by policy/slurm/hexashell_bench_*.sh and by HexaShell's scripts/sam3_service.sh.
P=/nfs/roberts/project/pi_dr877/ak3288
export HEXASHELL_PYTHON=$P/envs/hexashell-agent/bin/python            # agent side: Python 3.11 + HexaShell requirements.txt
export HEXASHELL_ROBOCASA_PYTHON=$P/envs/hexashell-bench/bin/python   # simulator side: setup_robocasa.sh of the bench clone
export HEXASHELL_ROBOCASA_ENV=$P/envs/hexashell-bench/bench-env.sh
export HEXASHELL_ROBOCASA_SPLIT=pretrain
export SAM3_PYTHON=$P/envs/sam3/bin/python
export SAM3_CHECKPOINT_PATH=/nfs/roberts/scratch/pi_dr877/ak3288/models/sam3/sam3.pt
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export TMPDIR=/tmp/$USER-hexashell; mkdir -p "$TMPDIR"
