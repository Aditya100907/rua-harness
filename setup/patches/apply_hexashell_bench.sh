#!/bin/bash
# The benchmark HexaShell clone (William's setup: HexaShell 0a2099b, its vendored RoboCasa b4684e6 patched by
# its own scripts/patch_third_party.py, split pretrain) plus our run_skill bridge
# (setup/patches/hexashell_run_skill.patch) and, since Nov 29 evening, the target split
# (hexashell_target_split.patch, for William's target run; pretrain is unchanged). docs/system_benchmark.md.
#
#   bash setup/patches/apply_hexashell_bench.sh [HEXASHELL_DIR]   (default $PROJ/apollo-lab/HexaShell_bench)
#
# The patch was written on 914d482 + target split; it applies unchanged on bare 0a2099b (checked Nov 28).
# Idempotent. Refuses a clone not at 0a2099b.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PATCH=$HERE/hexashell_run_skill.patch
HX=${1:-/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/HexaShell_bench}
cd "$HX"
head=$(git rev-parse --short=7 HEAD)
[ "$head" = 0a2099b ] || { echo "HexaShell at $head, expected 0a2099b"; exit 1; }
# Second patch, on top: the prompt v3 variant (03_api.skill_first.md, chosen by $RUA_PROMPT_VARIANT=skill_first;
# docs/hexashell_changes.md 2b). Without that variable the prompt is v2 as before.
FIRST=$HERE/hexashell_skill_first.patch
# Third patch, on top of that: prompt v4 (03_api.skill_v4.md, $RUA_PROMPT_VARIANT=skill_v4; docs/hexashell_changes.md 2c).
V4=$HERE/hexashell_skill_v4.patch
# Independent of the three above (another file): SAM3_DEVICE=cpu for services/sam3_server.py (docs/hexashell_changes.md 2d).
# The default (no SAM3_DEVICE) is the GPU, unchanged.
CPU=$HERE/hexashell_sam3_cpu.patch
if git apply --reverse --check "$CPU" 2>/dev/null; then
    echo "sam3_cpu already applied in $HX"
else
    git apply --check "$CPU"
    git apply "$CPU"
    echo "sam3_cpu applied to $HX"
fi
# Independent of all the others (protocol.py, sim.py, run.py): split "target" (docs/hexashell_changes.md 1), used
# only with --split target; pretrain and pretrain50 take the same code paths as before. Same text as William's tree.
TSPLIT=$HERE/hexashell_target_split.patch
if git apply --reverse --check "$TSPLIT" 2>/dev/null; then
    echo "target_split already applied in $HX"
else
    git apply --check "$TSPLIT"
    git apply "$TSPLIT"
    echo "target_split applied to $HX"
fi
if git apply --reverse --check "$V4" 2>/dev/null; then
    echo "run_skill, skill_first and skill_v4 already applied in $HX"; exit 0
fi
if git apply --reverse --check "$FIRST" 2>/dev/null; then
    git apply --check "$V4"
    git apply "$V4"
    echo "skill_v4 applied to $HX (run_skill and skill_first were already in)"; exit 0
fi
if git apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "run_skill already applied in $HX"
else
    git apply --check "$PATCH"
    git apply "$PATCH"
    echo "run_skill applied to $HX"
fi
git apply --check "$FIRST"
git apply "$FIRST"
git apply --check "$V4"
git apply "$V4"
echo "skill_first and skill_v4 applied to $HX: $(git diff --stat | tail -1)"
