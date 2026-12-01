# System benchmark: agent alone, policy alone, agent plus policy

Written Sat Nov 28 2026. The paper's second table: on RoboCasa's 18 atomic-seen tasks, target split, does
handing physical work to our trained policy help an LLM agent? Measured per episode: success, robot
seconds, wall seconds, LLM calls, tokens.

## The three conditions

Lettering as in Adi's priorities (`docs/STANDING_ORDERS.md`, priority 1).

| | condition | who runs it | what acts | code path |
|---|---|---|---|---|
| (a) | agent alone | William | HexaShell's agent with its own 19 robot calls (goto, gripper, drive, ...) | `python -m hexashell.benches.run --bench robocasa --split target` |
| (b) | policy alone | us | our checkpoint, the task's own instruction, no agent | `python -m policy.eval` |
| (c) | agent plus policy | us, once (a) exists | HexaShell's agent with one more call, `robot.run_skill`, which runs our checkpoint | same as (a), with the policy service and the run_skill prompt |

(a) and (c) run through the same HexaShell code (914d482 plus `setup/patches/hexashell_target_split.patch`
plus `setup/patches/hexashell_run_skill.patch`). The only difference is whether the policy service is up:
with `$RUA_POLICY_SOCKET` set, HexaShell's prompt-variant mechanism swaps `03_api.md` for
`03_api.skill.md` (the API table plus `run_skill`); without it, the prompt and `robot` are HexaShell's own,
byte for byte. Changes from HexaShell: `docs/hexashell_changes.md`.

## What must match

| item | value | where it is set | checked |
|---|---|---|---|
| kitchens and objects | RoboCasa target split: layouts and styles (1,1) to (10,10), `obj_instance_split="target"`, `clutter_mode=1`, the datasets' controller config | `--split target` (patch 1); `policy.sim.make_env` from the dataset's env kwargs | same scene for the same task and seed, 15/15 (`docs/hexashell_target_check.md`); 50-seed check in `runs/hexashell_target_check/` |
| seeds | 1000 + i, i = 0..49 per task (our evaluation seeds) | `--seed` per HexaShell episode; `--seed0 1000 --episodes 50` | open question 1 below |
| horizon | the official per-task horizon (20 Hz steps), e.g. OpenDrawer 750 | HexaShell `protocol.HORIZON`; ours `paths.horizon` (dataset registry) | identical for all 18 tasks (compared Nov 28) |
| episode end | first step at which `env._check_success()` holds, or the horizon | `CasaSim.step`; `policy.eval.run_episode` | same rule; in (c) the policy steps through `CasaSim.step` |
| policy checkpoint | the same file in (b) and (c); now `fs_mse_sentence_all18/ckpt_0300000.pt` (sentence, 18 tasks, 51.2%) | `--ckpt`; the service's `--ckpt` | |
| policy cameras | the checkpoint's own (`config.json` `cams`: left + wrist for the all18 runs), 256 x 256, dataset orientation | `PolicyRunner.cams`; the service tells the server which to render | first-obs images and state compared by the test job |
| agent's cameras | left, right, wrist at 512, as HexaShell shows them | HexaShell, unchanged | |
| LLM | the same model, endpoint, reasoning effort, max tokens, image window in (a) and (c) | `config/benches.yml` or `--set` | William's choice; open question 2 |
| agent limits | 40 replies per atomic task, 2 h wall clock, `skills: false`, the same SAM 3 setting | HexaShell defaults | keep them; do not raise them for (c) |
| commands to the policy in (b) | the env's own instruction (`ep_meta["lang"]`) | `policy.eval` | |

Things that differ on purpose: in (c) the agent chooses the words, the object and when to call the skill;
in (b) the policy gets the benchmark's instruction once and runs to the horizon.

## How to run (b): policy alone

```bash
# Bouchet, CPU node (or GPU); one row per episode in results/
CMD="python -m policy.eval --ckpt $PROJ/checkpoints/fs_mse_sentence_all18/ckpt_0300000.pt \
  --tasks OpenDrawer PickPlaceCounterToCabinet TurnOnMicrowave --episodes 50 --seed0 1000 --video 0"
sbatch --export=ALL,CMD="$CMD" policy/slurm/cpu_job.sbatch
```

Already run for all 18 tasks, seeds 1000 to 1049, at 300k steps (`results/2026-11-28_policy_only_fs_mse_sentence_all18_300000_<task>.csv`).
When William's seeds are known and differ, rerun with his seeds (`--seed0`, `--episodes`).

## How to run (c): agent plus policy

1. Apply the patches (idempotent): `bash setup/patches/apply_hexashell_run_skill.sh $PROJ/apollo-lab/HexaShell`.
2. Start the policy service in our env (one per checkpoint; it holds the model, CPU or GPU):
   `python -m policy.hexashell_tool.service --ckpt CKPT --socket /tmp/rua_policy_$SLURM_JOB_ID.sock --device cuda`
   (AF_UNIX paths must be short, so not under the project folder).
3. Write an env file for HexaShell's simulator server: its `bench-env.sh` plus
   `export RUA_HARNESS=$PROJ/apollo-lab/rua-harness` and `export RUA_POLICY_SOCKET=<the socket>`.
4. Run HexaShell exactly as for (a), with that env file:
   `hexashell.benches.run --bench robocasa --split target --task T --seed S --python $HPY --env-file ENVF`.

`policy/slurm/hexashell_run_skill_test.sh` does steps 1 to 4 with a scripted agent (HexaShell's
`script=` setting: cells from a file, no LLM) and compares with (b) on the same seeds. For real (c) runs,
replace the script with William's LLM settings. One policy service can serve episodes one after another;
for parallel episodes start one service per episode or per GPU.

What the model writes and gets back:

```python
r = robot.run_skill("open", object="drawer", instruction=robot.task.instruction, max_seconds=30)
print(r)
# Skill: open ran 600 steps (30.0 s), stopped at its time limit  [150 steps left]
#   sent: 'Open the drawer.'
# [picture attached: left, right at the end]
```

`object` / `target` can carry a pixel (`{'name': 'drawer', 'camera': 'left', 'uv': (x, y)}`, lifted to 3-D
with HexaShell's own `spot` on its depth view) or a start-frame point (`{'name': ..., 'xyz': ...}`), for
point-format checkpoints. Sentence checkpoints read `instruction` if given, else a sentence built from the
fields. The success flag never reaches the model: it is in the record (`events.jsonl`, `run_skill` events,
`grading_only`), and the model learns the outcome only from the episode ending, as after any other call.

Per-episode numbers come from HexaShell's record: `result.json` (`success`, `step`, `seconds`, `turns`,
`tokens`, `robot_calls`) and `events.jsonl` (`run_skill` events with steps, wall and model seconds).
`python -m policy.hexashell_run_skill_check summarize` turns a list of runs into a results CSV.

## Test of (c), scripted, no LLM (Nov 28, Bouchet, CPU node)

OpenDrawer, target split, checkpoint `fs_mse_sentence_all18/ckpt_0300000.pt` on CPU in the policy service.
The script is HexaShell's own scripted mode (`--set script=`), so the real sandbox, worker, proxy, host,
server and records run; only the LLM is replaced. No LLM was called. The prompt in the record has the
run_skill row (variant `skill`).

**Single call** (seed 1000, `robot.run_skill("open", object="drawer", instruction=robot.task.instruction,
max_seconds=30)`), job 34975907: success, 292 steps = 14.6 s robot time, the skill took 29.0 s wall (8.5 s of
it in the model), the episode 54.7 s wall including 24.0 s to open the scene. 0 LLM calls, 0 tokens.

**Same seeds as policy/eval.py, 10 seeds** (1000 to 1009, the script calls run_skill until the episode ends,
so it covers the same 750-step horizon as policy/eval.py):

| | HexaShell + run_skill | policy/eval.py (CPU) |
|---|---|---|
| success | 9/10 | 9/10 |
| same outcome per seed | 10/10 | |
| same step count per seed | 10/10 | |
| same scene (layout, instruction) | 10/10 | |
| first obs the policy sees (2 images, 16-number state) | identical, 0 difference, 10/10 | |
| mean wall s per episode | 52.8 (33.8 in run_skill, the rest opening the scene) | 113.7 (renders 3 cameras every step as camera obs; run_skill renders only the policy's 2 per chunk) |

CSVs: `results/2026-11-28_hexashell_scripted_run_skill_OpenDrawer_f64.csv`,
`results/2026-11-28_policy_only_cpu_fs_mse_sentence_all18_OpenDrawer_s1000x10_f64.csv`; records in
`$ROOT/runs/hexashell_run_skill/34975907/`.

**Why the first run differed, and the fix.** The first 10-seed run (job 34973677) gave 8/10 against 9/10,
with the same outcome on 9 seeds and the same step count on 1. A per-chunk trace (job 34975280,
`policy/slurm/hexashell_trace_check.sh`) showed: policy/eval.py and HexaShell's CasaSim run in our env give
identical trajectories; real HexaShell got the same first images and state but a first action 4e-10 off,
because the service sent the chunk as float32. The closed loop amplified that to 3 cm by step 80 and a
different outcome on seed 1000. With float64 chunks (job 34975680) the HexaShell trajectory is bit-identical
to policy/eval.py's at every chunk. Two lessons: the rollouts are chaotic, so single-seed outcomes flip on
tiny numeric changes (the GPU run of policy/eval.py, bf16, also gets 8/10 on these seeds, and fails seed
1000); and condition (b) and (c) should use the same device for the policy.

Not run: any LLM, any task but OpenDrawer, point-format checkpoints inside HexaShell (the pixel lift on the
host is untested in a real episode), the warm-server daemon, parallel episodes on one service.

## Open questions for when William's branch appears

Only `william/push-check` exists on GitHub now (checked Sat Nov 28, 15:10).

1. **Seeds.** Which seeds does he run on the target split? HexaShell's own seed sets (0-9 learn, 10-19
   validation, 20-49 test) exist only for `pretrain50`. Proposal: 1000 to 1049 per task, our evaluation
   seeds, so (b) needs no rerun. If he uses others, rerun (b) on his.
2. **Model and settings.** Which LLM (an open model through vLLM on Bouchet, per the standing orders, or a
   paid API, which needs Adi), reasoning effort, max tokens, image window, `skills` on or off, SAM 3 on or
   off. (c) must copy them exactly.
3. **Code base.** Does he run HexaShell 914d482 with our target-split patch, or his own port? If his
   own, check his scenes against `policy/hexashell_target_check.py` and rebase the run_skill patch on it.
4. **Which tasks first.** The 3 smoke tasks (OpenDrawer, PickPlaceCounterToCabinet, TurnOnMicrowave), then
   all 18. How many episodes per task he can afford (wall time: an agent episode takes minutes).
5. **Counting.** Tokens and LLM calls from `result.json` (`tokens`, `turns`); robot seconds = steps / 20.
   Whether his runs record wall time with or without the gateway's lost seconds.
6. **Prompt for (c).** Whether the skill row in `03_api.skill.md` is enough, or (c) should also add a line
   to the rules on when to hand over to the skill. That is part of the condition and must be fixed before
   the runs, not tuned on the test seeds.
7. **The run_skill cap.** 30 s per call; OpenDrawer's whole budget is 37.5 s. Keep the cap, or let one call
   use the episode's remaining steps.

## Matching William's baseline (Sat Nov 28, evening)

William's agent-alone baseline (a) is on `origin/cursor/hexashell-baseline-6294` (`docs/hexashell_baseline.md`
there). Adi's call: (b) and (c) run in his setup, and (c) uses our run_skill bridge (not his stub).

| item | William's (a) | our (b) and (c) | matches |
|---|---|---|---|
| HexaShell | 0a2099b, `/home/wpg7/HexaShell` | 0a2099b, `$PROJ/apollo-lab/HexaShell_bench` | yes |
| RoboCasa | vendored b4684e6 + HexaShell's `patch_third_party.py` | same; patched tree identical to the old clone's | yes |
| simulator env | his `.venvs` (not readable) | `envs/hexashell-bench` from the clone's own `setup_robocasa.sh` (pinned requirements; freeze identical to `envs/hexashell-robocasa`) | same pins |
| kitchen assets | not readable | our RoboCasa asset folder (download script identical at b4684e6 and 425684d) | not verified |
| split, seeds, tasks | pretrain, 1000-1009, OpenDrawer / PickPlaceCounterToCabinet / TurnOnMicrowave | same | yes |
| horizon | HexaShell `protocol.HORIZON` (OpenDrawer 750, PickPlace 750, Microwave 450) | same code | yes |
| model, endpoint | Qwen3.8-Flash-Next, `module load ycrc-llm` | same (c) | yes |
| agent settings | `config/benches.yml` (reasoning high, skills false, 40 replies, 2 h), SAM 3 on the episode GPU at 18300, A40 | same (c); SAM 3 weights `$SCR/models/sam3/sam3.pt` | yes |
| run_skill | stub patch, not applied | ours: `setup/patches/hexashell_run_skill.patch` (applies unchanged on bare 0a2099b; no target-split patch), prompt `03_api.skill.md`, 30 s per call | (c) only |
| CSV | `records_to_csv.py` | byte copy `scripts/william/records_to_csv.py` | yes |

Scene check against his records (task 2): skipped. `/home/wpg7` is `drwx------`, so his `result.json`
files (which store `layout_id`, `style_id`) are not readable from our account. Our records for seed 1000:
OpenDrawer layout 21 style 20, PickPlaceCounterToCabinet 27 / 18, TurnOnMicrowave 49 / 38. Ask William to
compare.

Known differences: (b) runs on CPU nodes (MuJoCo EGL without a GPU), (c) renders on the A40 (`--egl`), so
first frames may differ in the last bit; both dump the policy's first images (`RUA_SKILL_DUMP`) for a check.
The policy runs on CPU, float64 chunks, in both. The pretrain split's kitchens (layouts and styles up to 60)
are not the target split our checkpoints were trained on (layouts and styles 1 to 10), so lower scores than
our target-split evaluation are expected.

Scripts: `setup/patches/apply_hexashell_bench.sh`, `setup/hexashell_bench_env.sh` (HexaShell's env.sh
for this clone), `policy/slurm/hexashell_bench_policy_only.sh` (b), `policy/slurm/hexashell_bench_agent_plus_policy.sh` (c).

(b) is a scripted cell (no LLM): `robot.run_skill(..., instruction=robot.task.instruction, max_seconds=30)`
repeated until the episode ends. William's CSV writer counts that cell as `llm_calls` 1; in the (b) CSVs
`llm_calls` is set to 0 (no model call), tokens are 0.

### Results so far (pretrain split, seeds 1000-1009; CPU policy, float64)

| condition | checkpoint | OpenDrawer | PickPlaceCounterToCabinet | TurnOnMicrowave | all | OpenDrawer s1000-1006 (William's 7) | mean wall s / episode | LLM calls, tokens |
|---|---|---|---|---|---|---|---|---|
| (a) agent alone (William) | none | 0/10 [0, 28] | 0/10 [0, 28] | pending (endpoint 502, rerun) | 0/20 [0, 16] (2 tasks) | 0/7 | 936 / 592 / pending | 38.4 calls; 782k in, 89k out (2 tasks) |
| (b) policy alone | `fs_mse_sentence_all18/ckpt_0300000.pt` | 4/10 | 3/10 | 0/10 | 7/30 | 2/7 | 75.8 / 52.4 / 42.4 | 0, 0 |
| (b) policy alone | `fs_mse_sentence/ckpt_0020000.pt` (3-task smoke) | 1/10 | 1/10 | 0/10 | 2/30 | 1/7 | 54.9 / 62.0 / 42.0 | 0, 0 |
| (c) agent plus policy, prompt v2 | all18 300k | 0/10 | 0/10 | 3/10 | 3/30 [3, 26] | 0/7 | 780 / 434 / 314 | 33.3 calls; 633k in, 67k out |
| (c) agent plus policy, prompt v3 "skill first" (design variant) | all18 300k | 6/10 [31, 83] | 1/10 | 0/10 | 7/30 [12, 41] | 3/7 | 169 / 261 / 257 | 20.7 calls; 348k in, 30k out |
| (c) agent plus policy, prompt v4 "skill first, whole task, then by hand" (design variant) | all18 300k | 3/10 [11, 60] | 1/10 | 1/10 | 5/30 [7, 34] | 2/7 | 398 / 1122 / 422 (24 of 30 with SAM 3 on CPU) | 19.6 calls; 352k in, 31k out |

CSVs: `results/2026-11-28_policy_only_hexashell_pretrain_sentence_all18_300k.csv`,
`results/2026-11-28_policy_only_hexashell_pretrain_sentence_smoke_20k.csv` (code_commit `0a2099b-dirty rua-harness 92022e3`;
records in `$ROOT/runs/hexashell_bench/policy_only_*`). 10 episodes per task, so each rate has a wide interval
(4/10: 95% Wilson 17% to 69%). On the target split the same all18 checkpoint scores OpenDrawer 73/100,
PickPlace 41/100, Microwave 51/100; the drop here (Microwave 0/10 for both checkpoints) fits the new kitchens.
Microwave zero checked on seed 1001: the policy ran (57 chunks, 450 steps, render sane), the arm moved and
did not press the button.

### (a) agent alone: William's numbers (Sun Nov 29, 20:30)

Read from his records on Bouchet (`/home/wpg7/HexaShell/results/`, read-only; copied to
`results/parts/william_baseline/`, git-ignored). CSV `2026-11-27_agent_only_pretrain_n10.csv` (his
`records_to_csv.py`, code 0a2099b). His setup, from `result.json`: pretrain split, seeds 1000-1009,
Qwen3.8-Flash-Next on ycrc-llm, reasoning high, 8192 max tokens per reply, 40 replies, 2 h wall, `skills: false`,
SAM 3 on the episode's A40, step limits 750 / 750 / 450. Means per episode.

| task | success | wall s | LLM calls | input tokens | output tokens |
|---|---|---|---|---|---|
| OpenDrawer | 0/10 [0, 28] | 936 | 37.9 | 767k | 106k |
| PickPlaceCounterToCabinet | 0/10 [0, 28] | 592 | 38.9 | 796k | 73k |
| TurnOnMicrowave | pending (endpoint 502, rerun) | | | | |
| 2 valid tasks | 0/20 [0, 16] | 764 | 38.4 | 782k | 89k |

TurnOnMicrowave: all 10 rows end `gateway_error` (9 with 0 replies, seed 1000 after 6), so they are not
agent results; he is rerunning them. Cost columns are 0 in his CSV (Yale-hosted model). Failure analysis:
`docs/hexashell_agent_alone_failures.md` (20 of 26 valid episodes end at the 40-reply limit with steps left; the
drawer handle is never grasped; PickPlace grasps in 7/10 but never places).

Scenes: his `result.json` files are now readable. His pretrain seed 1000 kitchens (OpenDrawer 21/20, PickPlace
27/18, Microwave 49/38) equal ours in `HexaShell_bench`, so the scene check above passes for seed 1000; other
seeds not compared one by one (same code, same commit).

**Which of our rows match his split.**
- Match (pretrain, seeds 1000-1009, same HexaShell 0a2099b, same model and limits): every row of the table
  above: (b) policy alone (both checkpoints) and (c) prompts v2, v3 and v4. v2 is the (c) row for the paper's
  comparison; v3 and v4 are design variants tuned on these seeds.
- Do not match: the homing runs (v3 with and without `SKILL_HOME=1`, section "(c) prompt v3 with and without homing" below) use pretrain but seeds
  1010-1019, which he has not run. Our 18-task policy-alone CSVs (`2026-11-28_policy_only_fs_mse_sentence_all18_300000_<task>.csv`)
  are target split, seeds 1000-1099, our `policy/eval.py` on GPU, not HexaShell.
- His target run (`results/target_baseline`, job 35105082, running; 35096769 was cancelled at 17:31): 6
  OpenDrawer episodes so far, 0/6 [0, 39], mean 1415 s, 37.3 calls, 751k / 99k tokens. Kitchens for seeds
  1000-1004 equal our target evaluation's (layouts 3, 10, 7, 3, 8, as in `docs/hexashell_target_check.md`), and
  the instructions for 1000-1005 equal those in our CSV. On those 10 seeds our policy alone (eval.py, GPU) scores OpenDrawer 8/10, PickPlace 4/10,
  Microwave 4/10; a matching (b) and (c) through HexaShell on target is followups item 22.

### Target split, three-way, homing on (Sun Nov 29, followups item 22; partial, (a) and (c) running)

William's target run: HexaShell 0a2099b with the same target-split text, `--split target`, seeds 1000-1009,
OpenDrawer / PickPlaceCounterToCabinet / TurnOnMicrowave, Qwen3.8-Flash-Next on ycrc-llm (reasoning high, 8192
tokens per reply, 40 replies, 2 h), SAM 3 on an A40, step limits 750 / 750 / 450 (job 35105082, running). Ours:
the same clone setup (`HexaShell_bench` + `hexashell_target_split.patch`, applied Nov 29 evening), same seeds, model
and limits, 18-task sentence policy at 300k (CPU, float64), run_skill homes the arm first (`SKILL_HOME`), CPU nodes
with SAM 3 on the CPU (all 8 GPUs under our cap were busy), so our wall seconds are not comparable with his.
Scene check: OpenDrawer seed 1000 builds layout 3 / style 3, "Open the right drawer.", in his record and in both of
ours. Means per episode.

| condition | OpenDrawer | PickPlace | Microwave | all 3 [95% CI] | wall s / ep | LLM calls / ep | prompt / completion tokens / ep |
|---|---|---|---|---|---|---|---|
| (a) agent alone (William) | 0/7 so far [0, 35] | pending | pending | pending | 1349 (A40; OpenDrawer, 7 eps) | 37.7 | 756k / 100k |
| (b) policy alone via HexaShell, home at step 0 | 9/10 [60, 98] | 4/10 [17, 69] | 5/10 [24, 76] | 18/30 [42, 75] | 62 (CPU) | 0 | 0 / 0 |
| (c) agent + policy, prompt v2 + home (paper row) | running | running | running | pending | | | |
| (c) agent + policy, prompt v3 + home (design variant) | running | running | running | pending | | | |

(b) against `policy/eval.py` on the same seeds (GPU, bf16, no homing; `results/2026-11-28_policy_only_fs_mse_sentence_all18_300000_<task>.csv`):
8/10, 4/10, 4/10 = 16/30 [36, 70]. Same outcome on 26 of 30 seeds (OpenDrawer 1000 and Microwave 1001, 1004 succeed
only through HexaShell, Microwave 1005 only in eval.py), as expected from chaotic rollouts on another device plus 5 to
9 homing steps. So the target kitchens restore the policy's own numbers inside HexaShell (pretrain split: 7/30).
(b) homes only on the call at step 0 (`SKILL_HOME=start`, `docs/hexashell_changes.md` 2e); its later 30 s calls go
on from where the policy is. Jobs 35121747 (smoke, OpenDrawer 1000) and 35122070-2; records
`$ROOT/runs/hexashell_bench/policy_only_target_target_sentence_all18_300k_home/`; CSV
`results/2026-11-29_policy_only_hexashell_target_target_sentence_all18_300k_home.csv` (llm_calls column counts the
scripted cell as 1, as William's writer does; no model is called).

Running: (c) v2 + home 35121748 (OpenDrawer 1000) and 35122073-5; v3 + home 35122076-8 (records
`$HX/results/agent_plus_policy_target/target_sentence_all18_300k{,_prompt_v3}_home/`). His job writes
`2026-11-29_agent_only_target_n10.csv` when it ends (about 05:30 Nov 30). Fill the pending cells from followups
item 22.

### (c) prompt v2 and prompt v3, all 30 episodes (Sun Nov 29)

Same setup as above: pretrain split, seeds 1000-1009, Qwen3.8-Flash-Next via ycrc-llm (reasoning high, 40
replies), 18-task sentence policy at 300k behind run_skill (CPU, float64), A40. Prompt v2 is `03_api.skill.md`
(the row for William's comparison). Prompt v3 is a labelled design variant: v2 plus one sentence in the
run_skill row, "Call `robot.run_skill` first, with the task's own sentence; act by hand only if it fails"
(`03_api.skill_first.md`, `RUA_PROMPT_VARIANT=skill_first`, `docs/hexashell_changes.md` 2b). Means are per
episode. Step at first call: control step when the first run_skill started (0 = before any manual move).

| condition | task | success | mean wall s | LLM calls | prompt tokens | completion tokens | run_skill calls (episodes using it) | step at first call |
|---|---|---|---|---|---|---|---|---|
| v2 | OpenDrawer | 0/10 | 780 | 34.8 | 698k | 96.8k | 0.30 (3/10) | 227, 287, 600 |
| v2 | PickPlaceCounterToCabinet | 0/10 | 434 | 38.8 | 775k | 76.4k | 0.10 (1/10) | 701 |
| v2 | TurnOnMicrowave | 3/10 | 314 | 26.2 | 428k | 27.9k | 0.30 (3/10) | 0, 0, 389 |
| v2 | all | 3/30 | 509 | 33.3 | 633k | 67.0k | 0.23 (7/30) | median 287 |
| v3 | OpenDrawer | 6/10 | 169 | 12.0 | 168k | 23.8k | 1.20 (10/10) | 0 in all 10 |
| v3 | PickPlaceCounterToCabinet | 1/10 | 261 | 29.9 | 548k | 40.7k | 0.60 (6/10) | 0, 0, 0, 0, 49, 78 |
| v3 | TurnOnMicrowave | 0/10 | 257 | 20.1 | 330k | 23.9k | 0.90 (8/10) | 0 x6, 273, 372 |
| v3 | all | 7/30 | 229 | 20.7 | 348k | 29.5k | 0.90 (24/30) | 0 in 20 of 24 |
| v4 | OpenDrawer | 3/10 | 398 | 9.2 | 118k | 9.1k | 1.40 (10/10) | 0 in 9, 37 |
| v4 | PickPlaceCounterToCabinet | 1/10 | 1122 | 30.7 | 626k | 58.1k | 0.50 (5/10) | 0, 0, 20, 66, 422 |
| v4 | TurnOnMicrowave | 1/10 | 422 | 18.8 | 312k | 24.8k | 0.60 (5/10) | 0 in all 5 |
| v4 | all | 5/30 [7, 34] | 647 | 19.6 | 352k | 30.7k | 0.83 (20/30) | 0 in 16 of 20 |

v4 (Sun Nov 29, `03_api.skill_v4.md`, `RUA_PROMPT_VARIANT=skill_v4`, `docs/hexashell_changes.md` 2c): v3 plus
"for the whole task, with the task's own sentence word for word, default cap on the first call, then act by hand
if it fails". Successes: OpenDrawer 1002, 1003, 1009; PickPlace 1004; Microwave 1004. OpenDrawer 1000-1005 ran
on an A40 (job 35061326, SAM 3 on the GPU, rua-harness 8daf6c0, the commit in the CSV); YCRC cancelled that job
at 0% GPU use, and the other 24 episodes ran on CPU nodes with SAM 3 on the CPU (jobs 35069557, 35069558,
35069560, 35069561, 35070504; rua-harness f7bc1dd on branch command-format-study; `docs/hexashell_changes.md` 2d).
The cut-off GPU episode (OpenDrawer 1006) and one CPU episode cut off on a too-slow Cascade Lake node
(PickPlace 1005) are kept in `sentence_all18_300k_prompt_v4/invalid_cut_off/` and were rerun from the start.
Wall seconds of the CPU episodes include slower SAM 3 calls (0.16 to 1.6 s each against 0.05 to 0.11 s on an
A40) and software rendering, so v4's seconds column is not comparable with v2 and v3; success, LLM calls and
tokens are. CSV: `results/2026-11-29_agent_plus_policy_pretrain_prompt_v4.csv`.

What v4 shows: no gain over v3 (5/30 against 7/30, intervals overlap widely). The agent called run_skill less
often than in v3 (20 of 30 episodes, against 24), and PickPlace got longer and costlier (30.7 calls, 1122 s).
Prompt v4 was written after seeing v2 and v3 on these same 30 seeds, so even a gain here would need fresh seeds
to count. v2 stays the (c) row for William's comparison.

CSVs (William's format): `results/2026-11-29_agent_plus_policy_pretrain_prompt_v2.csv`,
`results/2026-11-29_agent_plus_policy_pretrain_prompt_v3.csv`. Records:
`$PROJ/apollo-lab/HexaShell_bench/results/agent_plus_policy_pretrain/sentence_all18_300k{,_prompt_v3}/`. Summary
script: `scripts/hexashell_skill_summary.py`. v2 OpenDrawer 1000-1006 ran Nov 28 (rua-harness 4a2cb93), the
other 23 v2 and all 30 v3 episodes Nov 29 (031f3e0); the v2 prompt is byte-identical in both.

What it shows (10 episodes per cell, wide intervals):
- v3 changes behaviour as intended: run_skill in 24 of 30 episodes (v2: 7), first call before any manual move
  in 20 of them. Tokens and time per episode fall by about half (prompt tokens 633k to 348k, wall 509 s to 229 s).
- All 7 v3 successes end inside a run_skill call (the policy's own success check fires). v3 OpenDrawer 6/10 is
  above policy alone 4/10 on the same seeds (successes 1000, 1002, 1003, 1007, 1008, 1009 against (b)'s 1002,
  1004, 1007, 1009). With the first call at step 0 the policy starts from the same state as in (b); the
  difference is within the noise of 10 episodes and of chaotic rollouts (GPU against CPU render, the agent's
  own `max_seconds`), not a measured gain.
- v3 is worse on TurnOnMicrowave (0/10 against v2 3/10): v2's 3 successes came from the agent pressing by hand
  (1002, 1009 with no run_skill; 1003 after a skill call), and policy alone scores 0/10 there. In v3 the agent
  often gave the press skill short caps (3 to 15 s). So "skill first" helps where the policy is good and hurts
  where it is not.
- v3 PickPlace 1/10 against policy alone 3/10: the agent wrote its own sentences naming the object ("Pick the
  tomato from the counter and place it in the cabinet.") and cut the cap to 20 to 30 s, then often declared
  `finish` early.

Endpoint outage. Yale's ycrc-llm endpoint returned 502 "upstream unavailable" from about 03:45 to 06:30 Nov 29,
then refused connections until about 07:30. 5 v2 episodes ended at step 0 with `gateway_error`; they are kept
in `sentence_all18_300k/invalid_gateway_error_20261129/` and were rerun. The job script now waits for the
endpoint before each episode, sets aside any `gateway_error` record, and resubmits itself 30 min later when
the endpoint is down.

Commands:

```bash
sbatch policy/slurm/hexashell_bench_agent_plus_policy.sh   # v2, all 3 tasks, 1000-1009; skips finished seeds
sbatch --time=24:00:00 --job-name=hx_agent_policy_v3 --export=ALL,PROMPT_VARIANT=skill_first,TAG=sentence_all18_300k_prompt_v3,CONDITION=agent_plus_policy_pretrain_prompt_v3 policy/slurm/hexashell_bench_agent_plus_policy.sh
```

### (c) prompt v3 with and without homing, fresh seeds 1010-1019 (Sun Nov 29, followups item 19)

Prompt v3 (skill first) with `SKILL_HOME=1` (run_skill homes the arm first, `docs/hexashell_changes.md` 2e)
against plain v3, on seeds 1010-1019 that no prompt was tuned on. Pretrain split, 3 smoke tasks,
Qwen3.8-Flash-Next on ycrc-llm (reasoning high, 8192 tokens per reply, 40 replies), 18-task sentence policy
at 300k (CPU, float64), CPU nodes with SAM 3 on the CPU, so the seconds column is not comparable with the A40
rows above or with William's. William has not run these seeds. Jobs: v3 35086723-5, 35093708/10/12; v3+home
35089458-60, 35093709/11/13 (all COMPLETED). Code 0a2099b-dirty, rua-harness 24c1267f-dirty. Means per episode.

| condition | task | success [95% CI] | mean wall s (CPU) | LLM calls | prompt tokens | completion tokens | run_skill calls (episodes using it) | step at first call |
|---|---|---|---|---|---|---|---|---|
| v3 | OpenDrawer | 2/10 [6, 51] | 1832 | 19.8 | 378k | 53.4k | 1.40 (10/10) | 0 in 8, 114, 169 |
| v3 | PickPlaceCounterToCabinet | 0/10 [0, 28] | 2342 | 33.7 | 654k | 72.3k | 0.20 (2/10) | 59, 174 |
| v3 | TurnOnMicrowave | 1/10 [2, 40] | 1580 | 20.3 | 316k | 22.6k | 0.60 (6/10) | 0 in all 6 |
| v3 | all | 3/30 [3, 26] | 1918 | 24.6 | 449k | 49.4k | 0.73 (18/30) | 0 in 14 of 18 |
| v3 + home | OpenDrawer | 2/10 [6, 51] | 1455 | 16.6 | 288k | 44.2k | 1.40 (10/10) | about 0 in 8 (0-9: homing steps), 159, 385 |
| v3 + home | PickPlaceCounterToCabinet | 3/10 [11, 60] | 2124 | 26.0 | 487k | 58.6k | 0.60 (6/10) | 0, 0, 23, 73, 161, 462 |
| v3 + home | TurnOnMicrowave | 2/10 [6, 51] | 1297 | 17.0 | 240k | 17.1k | 0.50 (5/10) | about 0 in all 5 (5-9) |
| v3 + home | all | 7/30 [12, 41] | 1626 | 19.9 | 339k | 40.0k | 0.83 (21/30) | about 0 in 15 of 21 |

"Step at first call" for v3 + home counts the homing steps (5 still steps plus 0 to 4 motion steps when the
call comes at the start).

Paired by seed: OpenDrawer same 2 successes (1013, 1018) in both; PickPlace gained 1012, 1015, 1017; Microwave
lost 1017, gained 1011 and 1015. 1 lost, 5 gained, exact McNemar p = 0.22: not a significant difference.

What it shows:
- Homing itself changed little. 21 of 22 homings ran at or near the episode start, from 0.7 to 2.8 cm and 2 to 5
  deg off the home pose (the reset pose is not exactly the demo median), and took 5 to 9 steps. One real
  off-path hand-off: PickPlace 1017, the agent called run_skill at step 462 with the arm 31 cm and 19 deg off;
  homing took 31 steps (ended 1.2 cm off) and the policy then succeeded.
- The other gains are the agent's choices, not homing: PickPlace 1012 and 1015 succeed in v3 + home from a
  run_skill call at step 0, while plain v3 never called run_skill on those seeds; Microwave 1011 and 1015 succeed
  in v3 + home without any run_skill call (pressed by hand). Run-to-run variation of the LLM agent (how often it
  calls the skill: 18 against 21 of 30 episodes) is as large as the effect being measured.
- v3 on fresh seeds is weaker than on the tuning seeds (3/30 against 7/30 on 1000-1009; OpenDrawer 2/10 against
  6/10), as expected for a prompt chosen on those seeds. Policy alone has not been run on 1010-1019 through
  HexaShell, so there is no matched (b) row for these seeds.
- Two (task, seed) pairs have two records (two jobs overlapped: v3 Microwave 1017, both successes; v3 + home
  Microwave 1018, both failures). The newest record is used; outcomes do not change either way.

CSVs: `results/2026-11-29_agent_plus_policy_pretrain_prompt_v3_s1010.csv`,
`results/2026-11-29_agent_plus_policy_pretrain_prompt_v3_home_s1010.csv` (`scripts/william/records_to_csv.py
--seeds 1010-1019`; per-job CSVs are on Bouchet in `results/`). Records:
`$PROJ/apollo-lab/HexaShell_bench/results/agent_plus_policy_pretrain/sentence_all18_300k_prompt_v3{,_home}_s1010/`.
Summary: `python3 scripts/hexashell_skill_summary.py <records dir> --seeds 1010-1019 --episodes`.

## Our 7 agent-plus-policy episodes: failure analysis (Sun Nov 29)

Condition (c), OpenDrawer, pretrain split, seeds 1000-1006 (William's 7), Qwen3.8-Flash-Next (reasoning high, 8192 max tokens per reply, 40 replies), 18-task sentence policy at 300k behind run_skill, prompt v2. Records: `$PROJ/apollo-lab/HexaShell_bench/results/agent_plus_policy_pretrain/sentence_all18_300k/OpenDrawer_s100{0..6}-*/` (result.json, events.jsonl, cells.jsonl). CSV: `results/2026-11-28_agent_plus_policy_hexashell_pretrain_sentence_all18_300k.csv`. Result: 0/7 [0, 35]. Same seeds: agent alone 0/7, policy alone 2/7 (1002, 1004).

| Seed | End | Replies | Steps used | run_skill | Before run_skill (or instead) | LLM s / wall s | Tokens in / out |
|---|---|---|---|---|---|---|---|
| 1000 | step budget (episode_over) | 29 | 750 | at step 227, 400 steps, cap 20 s chosen by the agent | SAM 3 find, measure, 36 goto, 5 drive, 6 BLOCKED moves; arm homed just before | 1278 / 1339 | 470k / 71k |
| 1001 | finish, no_budget | 30 | 740 | at step 600, 140 steps (7 s, all that was left) | manual grasp of a small round knob: shoulder joint limits from the front, closed empty 2.5 cm short from above; run_skill started from the grasp pose, not home | 275 / 326 | 589k / 42k |
| 1002 | no_tool_call | 28 | 257 | never | 14 measure, 7 goto; the last 4 replies hit the 8192-token cap inside reasoning with no tool call (3 nudges used), so the loop ended with 493 steps left | 511 / 539 | 486k / 92k |
| 1003 | finish, no_budget | 38 | 749 | at step 287, 400 steps, cap 20 s | staged approaches to the top-left handle BLOCKED against the counter overhang (5 BLOCKED); homed before run_skill; more manual tries after | 1079 / 1133 | 826k / 132k |
| 1004 | turn_limit (40) | 40 | 475 | never | 45 goto, 9 drive, 13 to_pixel; run_skill named in its reasoning from reply 10 on | 1076 / 1111 | 816k / 130k |
| 1005 | turn_limit (40) | 40 | 421 | never | 51 goto, 4 depth reads; run_skill named from reply 2 | 979 / 1012 | 784k / 123k |
| 1006 | turn_limit (40) | 40 | 640 | never | 19 drive, 26 look (searching for the right drawer); run_skill named from reply 10 | 1041 / 1083 | 1,003k / 123k |

What the model does before calling run_skill: it localizes the handle (SAM 3 `find`, `measure`, `to_world`), drives the base, and tries to grasp and pull the handle by hand with `goto` and `gripper`. Every episode logs BLOCKED moves (1 to 7), mostly joint limits or the arm pressing into the counter. It names run_skill in its reasoning early (replies 1 to 10 in all 7) but treats it as a fallback after manual tries fail.

Why it runs out:
- Reply limit, 3 of 7 (1004, 1005, 1006): 40 replies used with 110 to 329 steps left and no run_skill call.
- Step budget, 3 of 7 (1000, 1001, 1003): manual moves spend 227 to 600 of 750 steps first. The agent then gives the policy 140 to 400 steps and sets short caps (7 to 20 s). Policy-alone runs get 600-step calls repeated to the end of the episode.
- no_tool_call, 1 of 7 (1002): the model writes past the 8192-token reply cap while reasoning. Four truncated replies end the loop at step 257. Truncated replies also occur in 1000, 1003 and 1004.
- When run_skill does run, the policy starts from a moved base, and once (1001) from a non-home arm pose. Training demos start from the reset pose. Policy alone succeeds on 1002 and 1004, where (c) never handed over.

Cost: mean 35 replies, 711k input and 102k output tokens, 935 s wall per episode. 84 to 97% of wall time is model time (median 7 to 35 s per reply). Policy alone takes 81 s on average. No money spent (Yale-hosted model).

Implication for Track A: with this prompt, adding run_skill does not change agent-alone behaviour, because the model does not use the skill early. Next fixes, in order: prompt v3 "skill first" (run: see the v2 and v3 section above), a fixed handover (home the arm and restore the start base pose before run_skill, give the policy at least 600 steps), and a higher per-reply token cap or lower reasoning effort to remove no_tool_call. Each is one change, run on the same 7 seeds, then all 30.
