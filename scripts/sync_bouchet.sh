#!/bin/bash
# Send this repo's code to the Bouchet copy that jobs run from (no .git). Writes COMMIT so runs record the commit.
# From the Mac: rsync over ssh. On Bouchet (agent session in the git clone): local rsync into the same folder.
# SYNC_DRYRUN=1 lists what would change and copies nothing.
# If the jobs' folder is itself the git clone, there is nothing to copy: runs read the commit from git.
set -e
cd "$(dirname "$0")/.."
source scripts/on_bouchet.sh
DEST=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness
if [ "$ON_BOUCHET" = 1 ] && [ "$(cd "$DEST" && pwd -P)" = "$(pwd -P)" ]; then
  echo "this checkout is the jobs' folder ($DEST); nothing to sync (commit $(git rev-parse --short HEAD))"
  exit 0
fi
# COMMIT is only for the copy on Bouchet: remove it here after the copy, or local runs read a stale commit
# from it (paths.code_commit prefers COMMIT over git; before Nov 29 Mac runs recorded the last synced commit)
trap 'rm -f COMMIT' EXIT
git rev-parse --short HEAD > COMMIT
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "$(cat COMMIT)-dirty" > COMMIT; fi
if [ "$ON_BOUCHET" = 1 ]; then TARGET="$DEST/"; else TARGET="bouchet:$DEST/"; fi
# the primitives files and william/ are synced from their own worktree / not at all (rsync split, Dec 2); excluded here
# so this script is the one sync for this tree and COMMIT stays current (it was stale from Nov 29 to Dec 8)
rsync -a ${SYNC_DRYRUN:+-n -i} --exclude .git --exclude __pycache__ --exclude paper/build --exclude /results/ \
  --exclude /william/ --exclude /policy/primitives.py --exclude /policy/prim_eval.py --exclude '/policy/slurm/prim_*' \
  --exclude '/policy/slurm/primitives_*' --exclude '/scripts/prim_*' ./ "$TARGET"   # results are written on the cluster; never push them (a push overwrote results/parts on Nov 29)
echo "${SYNC_DRYRUN:+dry run, nothing copied: }synced $(cat COMMIT) to $TARGET"
