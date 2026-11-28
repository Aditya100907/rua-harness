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

## Test of (c), scripted, no LLM (job 34973677)

OpenDrawer, target split. Checkpoint `fs_mse_sentence_all18/ckpt_0300000.pt` on CPU.
Results: see "Results" below (filled in when the job finishes).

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
