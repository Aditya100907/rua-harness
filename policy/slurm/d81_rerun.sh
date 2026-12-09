#!/bin/bash
# D81 failure labels: re-run the selected failed episodes with video (same seed / init; check they still fail).
#   SRC=robocasa_single|robocasa_chain|libero_p sbatch ... --wrap "bash policy/slurm/d81_rerun.sh"
# Reads $SCR/d81/selection.json (policy.d81_select); writes $SCR/d81/<SRC>/ (mp4 + csv per episode or chain).
# NPROC parallel processes (default 10).
set -u
SRC=${SRC:?}; NPROC=${NPROC:-10}
PROJ=/nfs/roberts/project/pi_dr877/ak3288; SCR=/nfs/roberts/scratch/pi_dr877/ak3288; C=$PROJ/checkpoints
if [ "$SRC" = libero_p ]; then
  source $PROJ/apollo-lab/rua-harness/policy/slurm/libero_common.sh
else
  source $PROJ/apollo-lab/rua-harness/policy/slurm/common.sh
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if nvidia-smi -L > /dev/null 2>&1; then     # scavenge CPU job on a GPU node: software EGL (as eval_array.sbatch)
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
  export MUJOCO_EGL_DEVICE_ID=$(python -c "from mujoco.egl import egl_ext as E; print(len(E.eglQueryDevicesEXT()) - 1)")
fi
O=${OUTROOT:-$SCR/d81}/$SRC; mkdir -p $O
SEL=${SEL:-$SCR/d81/selection.json}
# guard (research agent, Dec 8): an empty selection must fail loudly, not finish as COMPLETED with nothing run
NSEL=$(python -c "import json; print(len(json.load(open('$SEL')).get('$SRC', [])))") || exit 2
[ "$NSEL" -gt 0 ] || { echo "no $SRC episodes in $SEL"; exit 2; }
echo "$SRC: $NSEL selected episodes"
case $SRC in
robocasa_single)
  # resume after preemption: skip episodes whose CSV already holds a row
  python -c "
import json, os; s=json.load(open('$SEL'))
for e in s['robocasa_single']:
    f = '$O/%s_s%s.csv' % (e['task'], e['seed'])
    if not (os.path.exists(f) and sum(1 for _ in open(f)) > 1): print(e['task'], e['seed'])" |
  xargs -P $NPROC -L 1 bash -c 'python -m policy.eval --ckpt '$C'/fsc_points_3d_dist_all18/ckpt_0150000.pt --tasks $0 \
    --seed0 $1 --episodes 1 --video 1 --save-traj --state-log --outdir '$O'/$0_s$1 --out '$O'/$0_s$1.csv > '$O'/$0_s$1.log 2>&1' ;;
robocasa_chain)
  export RUA_DRIVE_TUCK=-0.10,0,-0.25     # D37: tuck low at every seam
  python -c "
import json; s=json.load(open('$SEL')); d={}
for e in s['robocasa_chain']: d.setdefault(e['chain'], []).append(e['seed'])
json.dump(d, open('$O/seeds.json', 'w'))"
  for CH in cab fix sink; do
    for s in $(seq 0 $((NPROC / 3))); do
      python -m policy.ladder --ckpt $C/fsc_points_3d_dist_all18/ckpt_0240000.pt --chain $CH --mode gated_home_base_oracle2 \
        --seed0 2000 --episodes 395 --seeds-file $O/seeds.json --starts-file $PROJ/apollo-lab/rua-harness/policy/ladder_starts_v2.json --shard $s --nshards $((NPROC / 3 + 1)) --device cpu \
        --note d81_chain --state-log --video-dir $O/video --out $O/${CH}_shard$s.csv > $O/${CH}_shard$s.log 2>&1 &
    done
  done
  wait ;;
libero_p)
  # process substitution, not a pipe: the loop must run in this shell so that wait sees its background jobs
  while read T INITS; do
    N=${T#*/}
    python -m policy.libero.prim_eval --ckpt $C/libero_pilot_P_mse/ckpt_0010000.pt --prims-dir $SCR/libero_prims \
      --task $T --mode seq --grasp-rule lift3 --carry-rule demo --inits $INITS --video 999 --trace 999 --state-log \
      --out $O/$N.csv > $O/$N.log 2>&1 &
  done < <(python -c "
import json; s=json.load(open('$SEL')); d={}
for e in s['libero_p']: d.setdefault(e['task'], []).append(str(e['init']))
for t, v in d.items(): print(t, ' '.join(v))")
  wait ;;
esac
echo D81_RERUN_DONE $SRC
