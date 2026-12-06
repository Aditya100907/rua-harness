#!/bin/bash
# Add rua-harness's run_skill (the trained policy as a 15th robot call) to a HexaShell checkout at 914d482.
# Applies the target-split patch first (it is the base of this one).
#
#   bash setup/patches/apply_hexashell_run_skill.sh [HEXASHELL_DIR]   (default ~/apollo-lab/HexaShell)
#
# Idempotent. What the patch changes: docs/hexashell_changes.md, section 2.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PATCH="$HERE/hexashell_run_skill.patch"
HX=${1:-$HOME/apollo-lab/HexaShell}
bash "$HERE/apply_hexashell_target_split.sh" "$HX"
cd "$HX"
if git apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "run_skill already applied in $HX"
    exit 0
fi
git apply --check "$PATCH"
git apply "$PATCH"
echo "run_skill applied to $HX: $(git diff --stat -- hexashell prompts | tail -1)"
