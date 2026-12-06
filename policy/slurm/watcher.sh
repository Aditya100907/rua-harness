#!/bin/bash
# The cluster drives itself (Part M). A plain bash loop, no LLM. Submit once:
#   sbatch policy/slurm/watcher.sbatch
# Every 10 minutes it:
#   1. resubmits training runs that died before reaching their --steps (unless <run>/STOP exists)
#   2. submits an evaluation for every checkpoint that has none (marker files in <run>/scored/)
#   3. launches the next line of $ROOT/runs/queue.txt when GPUs are free under the cap
#   4. rebuilds the results tables
#   5. appends one line to $ROOT/logs/watcher.log
# Queue line format (one experiment per line, '#' comments allowed):
#   RUN_NAME | train.py arguments
#   POOL | RUN_NAME | train.py arguments      (POOL A, B, C on the regular partitions; S = scavenge, below)
# Pool S (Nov 29): the scavenge partition, preemptible, on top of the regular GPU_CAP and capped by SCAVENGE_CAP.
# Jobs go in with --requeue; a preempted job saves on SIGTERM, Slurm requeues it, and it resumes from
# train_state.pt. A run that dies anyway is resubmitted to scavenge by step 1. policy.train runs only.
# Score policy per run (config.json "tasks"): every 5k steps for a run on 3 tasks or fewer;
# for bigger runs every 50k steps and the final one. Episodes: 50, or 100 for a run's final checkpoint.
source /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/policy/slurm/common.sh
GPU_CAP=${GPU_CAP:-8}
SCAVENGE_CAP=${SCAVENGE_CAP:-16}   # GPUs on scavenge (pool S); the partition sets no per-user cap (Nov 29)
JOB_CAP=${JOB_CAP:-12}
EVAL_RESERVE=${EVAL_RESERVE:-0}   # scoring runs on CPU nodes now (YCRC cancels GPU jobs with 0% use)
CK=$PROJ/checkpoints
Q=${QUEUE_FILE:-$ROOT/runs/queue.txt}
QDONE=$ROOT/runs/queue_done.txt
LOG=${WATCHER_LOG:-$ROOT/logs/watcher.log}
touch $Q $QDONE

gpu_sum() {  # GPUs requested by my running and pending jobs (a 4-GPU job counts 4), $1 = partition filter
  # jobs pending on a dependency are not counted: they start only when the job they follow ends and frees its
  # GPU, so counting both double-counts that GPU and leaves one idle (Nov 29)
  squeue -u $USER -h -t R,PD -O "partition:20,reason:20,tres-per-job:40" | awk -v want="$1" \
    '{ sc = ($1 == "scavenge") } (want == "scavenge" && sc) || (want != "scavenge" && !sc)' \
    | awk '$2 != "Dependency"' | grep -oE "gpu(:[A-Za-z0-9_]+)?:[0-9]+" | awk -F: '{s+=$NF} END {print s+0}'  # typed requests (gpu:a40:1) too, Nov 28
}
gpus_in_use() { gpu_sum regular; }            # the regular 8-GPU cap; scavenge jobs do not count
scavenge_in_use() { gpu_sum scavenge; }       # pool S
jobs_in_use() { squeue -u $USER -h -r -t R -o "%P" | grep -c "^gpu"; }  # GPU jobs only; CPU arrays do not count
job_exists() { squeue -u $USER -h -n "$1" | grep -q .; }

best_partition() {  # earliest predicted start among the partitions we train on
  local best="" bt=99999999999 p t
  for p in ${TRAIN_PARTS:-gpu}; do   # Dec 2 GPU rules: general gpu partition only
    t=$(RUN=x ARGS=x sbatch --test-only --partition=$p $REPO/policy/slurm/train.sbatch 2>&1 | grep -o "start at [0-9T:-]*" | awk '{print $3}')
    [ -z "$t" ] && continue
    t=$(date -d "$t" +%s 2>/dev/null) || continue
    if [ "$t" -lt "$bt" ]; then bt=$t; best=$p; fi
  done
  echo ${best:-gpu}
}

launch_train() {  # run args [pool]; pool S goes to scavenge
  if [ -n "${DRYRUN:-}" ]; then echo "dry-$1${3:+-$3}"; return; fi
  POOL=${3:-} bash $REPO/policy/slurm/launch_train.sh "$1" "$2"
}

cycle() {
  local msg="" n_resub=0 n_eval=0 n_queue=0
  if [ -z "${QUEUE_ONLY:-}" ]; then
  # 1. dead training runs
  for d in $CK/*/; do
    run=$(basename $d)
    [ -f $d/config.json ] || continue
    [ -f $d/STOP ] && continue
    [ -f $d/CRASHED ] && continue          # needs a person: see <run>/last_job.log
    grep -q '"untrained": true' $d/config.json && continue
    want=$(python -c "import json;print(json.load(open('$d/config.json'))['steps'])")
    # progress = newest checkpoint's step (loading the 1.3 GB train_state.pt failed on the 8 GB agent node,
    # which made the watcher resubmit finished runs every cycle on Nov 27, 05:00 to 06:30)
    last=$(ls $d/ckpt_*.pt 2>/dev/null | grep -v '\.done\.pt' | sed 's/.*ckpt_0*\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
    have=${last:-0}
    [ "$have" -ge "$want" ] && continue
    if [ "$have" -lt "$want" ] && ! job_exists $run; then
      args=$(cat $d/args.txt 2>/dev/null)
      if [ "$(cat $d/pool.txt 2>/dev/null)" = S ]; then     # pool S runs go back to scavenge, under its own cap
        if [ -n "$args" ] && [ $(scavenge_in_use) -lt $SCAVENGE_CAP ]; then
          j=$(launch_train $run "$args" S); n_resub=$((n_resub+1)); msg="$msg resubS:$run@$have:$j"
        fi
      elif [ -n "$args" ] && [ $(gpus_in_use) -lt $GPU_CAP ]; then
        j=$(launch_train $run "$args"); n_resub=$((n_resub+1)); msg="$msg resub:$run@$have:$j"
      fi
    fi
  done
  # 2. unscored checkpoints
  for ck in $(ls $CK/*/ckpt_*.pt 2>/dev/null); do
    d=$(dirname $ck); run=$(basename $d)
    step=$(basename $ck .pt | sed 's/ckpt_0*//'); step=${step:-0}
    # only plain step checkpoints (ckpt_0020000.pt); helper files such as ckpt_0020000.progress.pt crashed
    # the watcher on Nov 29 (integer expression expected)
    [[ "$step" =~ ^[0-9]+$ ]] || continue
    # runs trained on primitive commands (config primitives_dir set: prim_*, prim6_3d, ...) are not scored on task
    # sentences, a whole-task eval measures nothing; their scoring is policy/prim_eval.py. Whole-task controls
    # trained without --primitives-dir (e.g. prim6_atomic) are scored as usual.
    grep -q '"primitives_dir": "' $d/config.json 2>/dev/null && continue
    mkdir -p $d/scored
    # LIBERO runs (docs/libero.md): CPU eval array per suite, one element per task; every 20k steps
    # (20 episodes per task) and the final checkpoint (50, the benchmark's init states)
    if [[ $run == libero_* ]]; then
      [ -f $d/scored/$step ] && continue
      read lwant lsuites <<< $(python -c "
import json; c=json.load(open('$d/config.json')); print(c['steps'], ' '.join(sorted({t.split('/')[0] for t in c['tasks']})))")
      leps=0; [ "$step" -ge "$lwant" ] && leps=50; [ $leps -eq 0 ] && [ $((step % 20000)) -eq 0 ] && leps=20
      if [ $leps -gt 0 ]; then
        for su in $lsuites; do
          j=$(CKPT=$ck SUITE=$su EPISODES=$leps sbatch --parsable --job-name=evallib_${run}_$step --array=0-9 \
              $REPO/policy/slurm/libero_eval_array.sbatch) && msg="$msg evallibero:${run}@$step:$su:$j"
        done
      fi
      touch $d/scored/$step; continue
    fi
    [ -f $d/scored/$step ] && { { grep -qE "objsplit2?_train" $d/config.json 2>/dev/null && [ ! -f $d/scored/${step}_ho ]; } || { grep -q "Twin" $d/config.json 2>/dev/null && { [ ! -f $d/scored/${step}_twin ] || [ ! -f $d/scored/${step}_twinswap ]; }; } || { [[ $run == gen_* ]] && grep -qE "\"steps\": $step[,}]" $d/config.json && [ ! -f $d/scored/${step}_gen ]; } || continue; }
    grep -q '"untrained": true' $d/config.json 2>/dev/null && { touch $d/scored/$step; continue; }
    read ntasks want tasks <<< $(python -c "
import json; c=json.load(open('$d/config.json')); print(len([t for t in c['tasks'] if 'Twin' not in t]), c['steps'], ' '.join(c['tasks']))")
    final=0; [ "$step" -ge "$want" ] && final=1
    if [ "$ntasks" -gt 3 ] && [ $final -eq 0 ] && [ $((step % 50000)) -ne 0 ]; then touch $d/scored/$step; continue; fi
    if [ "$ntasks" -le 3 ] && [ $final -eq 0 ] && [ $((step % 5000)) -ne 0 ]; then touch $d/scored/$step; continue; fi
    eps=50; [ $final -eq 1 ] && eps=100
    conc=$ntasks                          # CPU jobs: no GPU cap
    # twin-trained runs: the virtual twin task is scored separately on held-out twin scenes (L3)
    if echo "$tasks" | grep -q "Twin"; then
      if [ ! -f $d/scored/${step}_twin ]; then
        TJ=$ROOT/runs/twin_heldout50.json
        j3=$(CKPT=$ck TASKS="PickPlaceCounterToCabinetTwin" EPISODES=50 NOTE=${run}_${step}_twinL3 \
             EVAL_ARGS="--demo-scenes $TJ" sbatch --parsable --job-name=evaltw_${run}_$step --array=0 \
             $REPO/policy/slurm/eval_array.sbatch) && \
        j4=$(CKPT=$ck TASKS="PickPlaceCounterToCabinetTwin" EPISODES=50 NOTE=${run}_${step}_twinpoint \
             EVAL_ARGS="--demo-scenes $TJ --twin-point" sbatch --parsable --job-name=evaltp_${run}_$step --array=0 \
             $REPO/policy/slurm/eval_array.sbatch) && touch $d/scored/${step}_twin && msg="$msg evaltwin:${run}@$step:$j3,$j4"
      fi
      # third twin eval: swapped scenes (twin on the demo path, true target moved off it; docs/twin_data.md)
      if [ ! -f $d/scored/${step}_twinswap ]; then
        TJ=$ROOT/runs/twin_heldout50.json
        j5=$(CKPT=$ck TASKS="PickPlaceCounterToCabinetTwin" EPISODES=50 NOTE=${run}_${step}_twinswap \
             EVAL_ARGS="--demo-scenes $TJ --twin-swap" sbatch --parsable --job-name=evalts_${run}_$step --array=0 \
             $REPO/policy/slurm/eval_array.sbatch) && touch $d/scored/${step}_twinswap && msg="$msg evaltwinswap:${run}@$step:$j5"
      fi
      tasks=$(echo $tasks | tr " " "\n" | grep -v Twin | tr "\n" " "); ntasks=$(echo $tasks | wc -w); conc=$ntasks
    fi
    if [ ! -f $d/scored/$step ]; then
      ea=""; [ "$ntasks" -le 3 ] && ea="--save-traj"    # trajectories for failure sorting (E5)
      # runs trained on masked images (mask_frac > 0) are scored with the same oracle masks at test time; without
      # them a policy trained only on masked inputs sees unmasked ones (Dec 1: 3D + masks seed 0 scored 50% vs 68%)
      python -c "import json,sys;c=json.load(open('$d/config.json'));sys.exit(0 if c.get('mask_dir') and float(c.get('mask_frac') or 0)>0 else 1)" \
        && ea="$ea --mask oracle"
      j=$(CKPT=$ck TASKS="$tasks" EPISODES=$eps EVAL_ARGS="$ea" sbatch --parsable --job-name=eval_${run}_$step \
          --array=0-$((ntasks-1))%$conc $REPO/policy/slurm/eval_array.sbatch) && touch $d/scored/$step \
          && n_eval=$((n_eval+1)) && msg="$msg eval:${run}@$step:$j"
    fi
    # object-split runs: also score the held-out objects (validation half; the test half stays locked)
    # split v2 (Nov 28, leak-free; docs/heldout_split.md) for runs trained on objsplit2_*, else the leaky v1;
    # only the val tasks the run trained on are scored
    vj=$SCR/splits/objsplit_val.json; grep -q "objsplit2_train" $d/config.json 2>/dev/null && vj=$SCR/splits/objsplit2_val.json
    if grep -qE "objsplit2?_train" $d/config.json && [ ! -f $d/scored/${step}_ho ]; then
      vt=$(python -c "import json;c=json.load(open('$d/config.json'));print(' '.join(t for t in json.load(open('$vj')) if t in c['tasks']))")
      nv=$(echo $vt | wc -w)
      [ "$nv" -gt 0 ] && j2=$(CKPT=$ck TASKS="$vt" EPISODES=$eps NOTE=${run}_${step}_heldoutval EVAL_ARGS="--demo-scenes $vj" \
          sbatch --parsable --job-name=evalho_${run}_$step --array=0-$((nv-1))%1 $REPO/policy/slurm/eval_array.sbatch) \
          && touch $d/scored/${step}_ho && msg="$msg evalheldout:${run}@$step:$j2"
      [ "$nv" -eq 0 ] && touch $d/scored/${step}_ho
    fi
    # generalization test (Adi, Nov 28, top of Track B): final checkpoint of gen_* runs on held-out objects,
    # perfect points with 1, 3, 5 cm of error, and with the object name dropped (the policy has no name for it)
    if [ $final -eq 1 ] && [[ $run == gen_* ]] && [ ! -f $d/scored/${step}_gen ]; then
      vt=$(python -c "import json;c=json.load(open('$d/config.json'));print(' '.join(t for t in json.load(open('$vj')) if t in c['tasks']))"); nv=$(echo $vt | wc -w)
      gj=""
      # sentence checkpoints ignore point error and the structured-name drop (code review Nov 29): skip them
      grep -q '"format": "sentence' $d/config.json && nv=0
      [ "$nv" -gt 0 ] && for mode in err1:--point-error-cm=1 err3:--point-error-cm=3 err5:--point-error-cm=5 noname:--drop=name noname_err3:"--drop=name --point-error-cm=3"; do
        tag=${mode%%:*}; ea=${mode#*:}
        jx=$(CKPT=$ck TASKS="$vt" EPISODES=$eps NOTE=${run}_${step}_heldoutval_$tag EVAL_ARGS="--demo-scenes $vj $ea" \
             sbatch --parsable --job-name=evalgen_${run}_$tag --array=0-$((nv-1))%1 $REPO/policy/slurm/eval_array.sbatch) && gj="$gj,$jx"
      done
      touch $d/scored/${step}_gen; msg="$msg evalgen:${run}@$step:$gj"
    fi
  done
  # 2b. Part N sweeps on the final checkpoint of every point-format run (once)
  for d in $CK/*/; do
    run=$(basename $d)
    [[ $run == libero_* ]] && continue        # RoboCasa sweeps only
    [ -f $d/config.json ] || continue
    fmt=$(python -c "import json;print(json.load(open('$d/config.json')).get('format','sentence'))")
    case $fmt in points_2d|points_3d|points_3d_rgb) ;; *) continue ;; esac
    want=$(python -c "import json;print(json.load(open('$d/config.json'))['steps'])")
    fck=$(printf "%s/ckpt_%07d.pt" $d $want)
    [ -f $fck ] && [ ! -f $d/scored/sweeps ] || continue
    tasks=$(python -c "import json;print(' '.join(json.load(open('$d/config.json'))['tasks']))")
    j=$(TASKS="$tasks" bash $REPO/policy/slurm/sweeps.sh $fck 50) && touch $d/scored/sweeps && msg="$msg sweeps:$run:$j"
  done
  # 2c. test-time depth-noise sweep (clean, d435, d435_x2, zed2) on the final checkpoint of every
  #     point-map run on the 3 smoke tasks (real-robot track, docs/sim_to_real.md section 3), once
  for d in $CK/*/; do
    run=$(basename $d)
    grep -q '"primitives_dir": "' $d/config.json 2>/dev/null && continue   # primitive runs: no whole-task noise sweep
    [ -f $d/config.json ] || continue
    fmt=$(python -c "import json;print(json.load(open('$d/config.json')).get('format','sentence'))")
    case $fmt in points_3d|points_3d_dist) ;; *) continue ;; esac
    want=$(python -c "import json;print(json.load(open('$d/config.json'))['steps'])")
    fck=$(printf "%s/ckpt_%07d.pt" $d $want)
    [ -f $fck ] && [ ! -f $d/scored/noise ] || continue
    j=$(bash $REPO/policy/slurm/noise_sweep.sh $fck 50) && touch $d/scored/noise && msg="$msg noise:$run:$j"
  done
  # 2d. composite-piece runs (compft_*, followups item 1): the final checkpoint on the 5 gate composites, scripted
  #     subtask sentences, demos 0-19 (never trained on), demo and horizon budgets, once. The checkpoint's own
  #     norm_stats.json carries its per-subtask statistics when it was trained with --composite-seg-stats.
  for d in $CK/compft_*/; do
    [ -f $d/config.json ] || continue
    run=$(basename $d)
    want=$(python -c "import json;print(json.load(open('$d/config.json'))['steps'])")
    fck=$(printf "%s/ckpt_%07d.pt" $d $want)
    [ -f $fck ] && [ ! -f $d/scored/composite ] || continue
    cj=""
    for B in demo horizon; do
      jx=$(CKPT=$fck NOTE=${run}_${want}_$B BUDGET=$B TASKS="StackBowlsCabinet KettleBoiling WashLettuce DeliverStraw PrepareCoffee" \
           sbatch --parsable --job-name=comp_${run}_$B --array=0-4 $REPO/policy/slurm/composite_policy_array.sbatch) && cj="$cj,$jx"
    done
    mkdir -p $d/scored; touch $d/scored/composite; msg="$msg composite:$run:$cj"
  done
  # 2e. multi-step scoring without homing (varied-starts helper, Nov 29; docs/varied_starts.md): the final checkpoint
  #     of compft_* and vs_* runs on the chain ladders (gated + step 2 alone, seeds of ladder_sentence_all18_300k) and
  #     the 18-task hand-off from agent poses (start, agent), once. vs_* runs also get the 5 composites (as 2d).
  for d in $CK/compft_*/ $CK/vs_*/; do
    [ -f $d/config.json ] || continue
    run=$(basename $d)
    want=$(python -c "import json;print(json.load(open('$d/config.json'))['steps'])")
    fck=$(printf "%s/ckpt_%07d.pt" $d $want)
    [ -f $fck ] || continue
    mkdir -p $d/scored
    if [ ! -f $d/scored/multistep ]; then
      jx=$(bash $REPO/policy/slurm/multistep_score.sh $fck ${run}_${want}) && touch $d/scored/multistep && msg="$msg multistep:$run:$jx"
    fi
    if [[ $run == vs_* ]] && [ ! -f $d/scored/composite ]; then
      cj=""
      for B in demo horizon; do
        jx=$(CKPT=$fck NOTE=${run}_${want}_$B BUDGET=$B TASKS="StackBowlsCabinet KettleBoiling WashLettuce DeliverStraw PrepareCoffee" \
             sbatch --parsable --job-name=comp_${run}_$B --array=0-4 $REPO/policy/slurm/composite_policy_array.sbatch) && cj="$cj,$jx"
      done
      touch $d/scored/composite; msg="$msg composite:$run:$cj"
    fi
  done
  fi   # end of steps 1, 2, 2b, 2c, 2d, 2e (skipped with QUEUE_ONLY=1, for tests)
  # 3. queue, with GPU pools (Adi, Nov 28): A = fast 3-task experiments (4), B = long runs (3),
  #    C = open model and HexaShell (1). Lines: "POOL | RUN | ARGS" or "RUN | ARGS" (pool from length).
  #    A pool may exceed its share only when the other pools have nothing queued.
  while [ $(gpus_in_use) -lt $((GPU_CAP - EVAL_RESERVE)) ] && [ $(jobs_in_use) -lt $JOB_CAP ]; do
    pick=""; pickpool=""
    declare -A used=([A]=0 [B]=0 [C]=0) queued=([A]=0 [B]=0 [C]=0)
    for jn in $(squeue -u $USER -h -t R,PD -o "%j|%P" | grep "|gpu" | cut -d"|" -f1); do
      pl=$(cat $CK/$jn/pool.txt 2>/dev/null || echo C); used[$pl]=$(( ${used[$pl]:-0} + 1 ))
    done
    mapfile -t LINES < <(grep -v '^\s*#' $Q | grep -v '^\s*$')
    for line in "${LINES[@]}"; do
      nf=$(echo "$line" | awk -F'|' '{print NF}')
      if [ "$nf" -ge 3 ]; then pl=$(echo "$line" | cut -d'|' -f1 | xargs)
      else st=$(echo "$line" | grep -o -- '--steps [0-9]*' | awk '{print $2}'); pl=A; [ "${st:-0}" -gt 30000 ] && pl=B; fi
      [ "$pl" = S ] && continue                    # pool S is launched below, on scavenge
      queued[$pl]=$(( ${queued[$pl]:-0} + 1 ))
    done
    declare -A share=([A]=4 [B]=3 [C]=1)
    for want_borrow in 0 1; do
      for line in "${LINES[@]}"; do
        nf=$(echo "$line" | awk -F'|' '{print NF}')
        if [ "$nf" -ge 3 ]; then pl=$(echo "$line" | cut -d'|' -f1 | xargs)
        else st=$(echo "$line" | grep -o -- '--steps [0-9]*' | awk '{print $2}'); pl=A; [ "${st:-0}" -gt 30000 ] && pl=B; fi
        [ "$pl" = S ] && continue
        if [ ${used[$pl]} -lt ${share[$pl]} ]; then pick="$line"; pickpool=$pl; break 2; fi
        if [ $want_borrow = 1 ]; then
          others=0; for o in A B C; do [ $o != $pl ] && [ ${used[$o]} -lt ${share[$o]} ] && [ ${queued[$o]} -gt 0 ] && others=1; done
          [ $others = 0 ] && { pick="$line"; pickpool=$pl; break 2; }
        fi
      done
    done
    [ -z "$pick" ] && break
    nf=$(echo "$pick" | awk -F'|' '{print NF}')
    if [ "$nf" -ge 3 ]; then run=$(echo "$pick" | cut -d'|' -f2 | xargs); args=$(echo "$pick" | cut -d'|' -f3- | xargs)
    else run=$(echo "$pick" | cut -d'|' -f1 | xargs); args=$(echo "$pick" | cut -d'|' -f2- | xargs); fi
    grep -vxF "$pick" $Q > $Q.tmp; mv $Q.tmp $Q
    if [ -d $CK/$run ] || job_exists $run; then echo "$(date +%F_%T) SKIP exists $pick" >> $QDONE; continue; fi
    mkdir -p $CK/$run; echo "$args" > $CK/$run/args.txt; echo $pickpool > $CK/$run/pool.txt
    j=$(launch_train $run "$args"); echo "$(date +%F_%T) $j pool $pickpool $pick" >> $QDONE
    n_queue=$((n_queue+1)); msg="$msg queue:$run:$pickpool:$j"
  done
  # 3b. pool S: "S | RUN | ARGS" lines on scavenge, while scavenge GPUs < SCAVENGE_CAP (not part of GPU_CAP)
  while [ $(scavenge_in_use) -lt $SCAVENGE_CAP ]; do
    pick=$(grep -v '^\s*#' $Q | grep -E '^\s*S\s*\|' | head -1)
    [ -z "$pick" ] && break
    run=$(echo "$pick" | cut -d'|' -f2 | xargs); args=$(echo "$pick" | cut -d'|' -f3- | xargs)
    grep -vxF "$pick" $Q > $Q.tmp; mv $Q.tmp $Q
    if [ -d $CK/$run ] || job_exists $run; then echo "$(date +%F_%T) SKIP exists $pick" >> $QDONE; continue; fi
    if [[ $run == libero_* || $run == pointer_* ]]; then echo "$(date +%F_%T) SKIP pool S takes policy.train runs only $pick" >> $QDONE; continue; fi
    mkdir -p $CK/$run; echo "$args" > $CK/$run/args.txt; echo S > $CK/$run/pool.txt
    j=$(launch_train $run "$args" S); echo "$(date +%F_%T) $j pool S $pick" >> $QDONE
    n_queue=$((n_queue+1)); msg="$msg queue:$run:S:$j"
    [ -n "${DRYRUN:-}" ] && break                 # dry runs submit nothing, so the count never rises
  done
  # 4. tables
  (cd $REPO && python scripts/make_tables.py > /dev/null 2>&1) || msg="$msg tables:FAILED"
  echo "$(date +%F_%T) gpus=$(gpus_in_use)/$GPU_CAP scav=$(scavenge_in_use)/$SCAVENGE_CAP jobs=$(jobs_in_use) resub=$n_resub eval=$n_eval queue=$n_queue qleft=$(grep -cv '^\s*#\|^\s*$' $Q)$msg" >> $LOG
}

if [ -n "${SOURCE_ONLY:-}" ]; then return 0 2>/dev/null || exit 0; fi   # tests: define functions only
if [ "${1:-}" = "once" ]; then cycle; exit 0; fi
while true; do
  # a failing cycle (a bash error on some odd file) must not end the watcher: run it in a subshell, log, go on
  ( cycle ) || echo "$(date +%F_%T) CYCLE ERROR rc=$? (see watcher stdout); continuing" >> $LOG
  [ -f $ROOT/runs/WATCHER_STOP ] && { echo "$(date +%F_%T) stop file seen" >> $LOG; exit 0; }
  sleep ${PERIOD:-600}
done
