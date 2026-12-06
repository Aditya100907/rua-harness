# For William: start here

Current as of Saturday night, Dec 5 2026. This is the one page you need. Older notes are below the line at the end.

## Your two tasks

### 1. HexaShell + the policy on the three LIBERO-PRO swap tasks (seeds 0-9)
- **Context.** On `libero_spatial_swap`, `libero_object_swap` and `libero_goal_swap` (task 0 each, seeds 0-9), your agent
  alone got 14/30 (3, 9, 2). Our policy alone got 0/30. The swap moves the objects 17-30 cm from where they were in the
  policy's training demos, and the policy does not follow them. It scores 8/9 on the unswapped versions of the same tasks,
  and our scenes match LIBERO-PRO's to 0.0 cm, so the 0/30 is real.
- **The question.** When the policy fails, does the agent notice and fall back to its own tools?
- **Report, per task and seed:** success, LLM calls, prompt and completion tokens, wall time, and whether the agent fell
  back (used its own tools after a `run_skill` call that did not finish the job).
- **Good looks like:** at least your agent-alone 14/30 on the same seeds, with each fallback visible in the records. A
  result above 14/30 means the policy added something; below it means handing off cost you episodes.

### 2. The step-done check
Any method that decides from the camera images whether a step succeeded, or when the robot should stop.
- **Baseline to beat:** Qwen3.8-Flash-Next asked one yes/no question per step on the final frame: 43/120 at 128 px (what
  the agent sees), 58/120 at 512 px, on the same 60 LIBERO episodes.
- **Good looks like:** above 58/120 on those same 120 (episode, step) pairs, with few false "done" answers (stopping early
  is the costly mistake), at a cost per check the loop can afford.

## What we already learned about the done-check (your starting point)
- **Resolution fixed the cases that are visible.** Stove on: 4/15 at 128 px, 15/15 at 512 px. Moka pot on the stove: 7/11, then 11/11.
- **One question had a wording bug.** It asked about the tomato sauce "bottle". The sauce is a can, and a separate ketchup
  bottle stands on the table. 3/20 at 128 px, 1/20 at 512 px.
- **Two cases cannot be seen from these cameras.** The bowl inside a closed drawer (0/20 at 512 px), and whether the
  drawer is fully closed: the front camera sees the cabinet edge-on (4/20).
- Almost every error is "no" when the step is actually done.

## What is still open, in order
1. A check that runs during a step, so the robot stops when the step is done (today the policy keeps acting and can undo it).
2. The hidden and hard-view cases: use the wrist camera, compare before and after, use depth measurements.
3. The RoboCasa kitchens, where the agent said "done" falsely in 28 of 30 episodes.
4. Measuring with perception tools (positions, distances, contact) instead of asking a model.
5. What to do after a "no": retry, change the target, or hand back to the agent.
6. Wiring it into the agent loop.

## Where everything is
- **Tool wrapper and how-to:** `william/run_skill_howto.md`. It covers the policy as `robot.run_skill` inside HexaShell: the patch, the policy
  service, the environment variables, and a working job script. RoboCasa is wired and tested. LIBERO has no HexaShell
  bridge yet; the how-to gives the LIBERO policy's interface and the scene loader that matches LIBERO-PRO exactly.
- **Done-check test set:** `william/gate4_libero/`.
  - `frames/`: the final front and wrist frames of the 60 gate-4 LIBERO episodes at 512 px, color and depth (uint16 millimetres).
    The episodes are LIBERO-10 tasks 0, 2 and 3, scenes 0-19, oracle targets.
  - `steps.csv`: the simulator's answer for each expected step, 120 pairs.
- **How a done-check is scored:** `william/gate4_libero/SCORING.md`.
- **On Bouchet, readable by group pi_dr877:** `/nfs/roberts/project/pi_dr877/shared/rua_for_william/`
  - `checkpoints/libero_pro_A_mse/ckpt_0010000.pt`: the LIBERO policy trained on the three swap tasks' base versions.
    `libero_pilot_A_mse/ckpt_0010000.pt` is the 13-task LIBERO policy. Also: RoboCasa `fs_mse_sentence_all18/ckpt_0300000.pt`
    (sentence) and `fsc_points_3d_dist_all18/ckpt_0150000.pt` (3D point), and the pointers `pointer_v1/` and `pointer_libero_v1/`.
  - `episodes/libero_pro_policy_alone/`: our 0/30 runs, with videos.
  - `episodes/gate4_libero_rerun_finalstate/`: the 60 episodes behind the test set: videos, final sim states and LLM call logs.
  - `episodes/gate4_libero_original/`: the first gate-4 run, video only.
  - `results/`: the CSVs for all of the above, plus the Qwen done-check answers and call logs.
- **Earlier HexaShell + policy runs on RoboCasa (Nov 28-29, a record).** Agent + policy scored 3/30, 7/30 and 5/30 across
  three prompt versions; policy alone through HexaShell scored 7/30.
  - Records: `/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/HexaShell_bench/results/`.
  - CSVs: `results/2026-11-28_*hexashell*`.
  - Every change we made to HexaShell: `docs/hexashell_changes.md`.

## Who owns what
- **You:** everything that runs inside HexaShell (agent alone, and HexaShell + the policy, on LIBERO-PRO and RoboCasa), and
  the step-done check in any form (VLM question, perception-tool check, learned head). We will not build, run, tune or
  score either. What we did there before is the record above, and it stops there.
- **Us (Adi's side):** policy training and scoring, policy alone, the bare loop (Qwen picks the skill), the pointer, the
  B-spline and capacity tests, and the paper tables.
- **What we need from you:**
  1. Your per-seed LIBERO-PRO agent-alone results, readable by group pi_dr877 (or copied to `/nfs/roberts/project/pi_dr877/shared/rua_for_william/from_william/`), so the
     rows pair seed by seed.
  2. When a done-check exists, the call (frames + step -> done) and its cost. Until then our loop uses the simulator's
     answer, labelled as a placeholder.

---

## Older notes (Nov 28 - Dec 2)

# For William: run_skill, hexashell_changes.md and STATUS.md, his branch vs ours

(The earlier note on what simlib gives the agent side moved to `docs/simlib_for_william.md`.)

Written Sat Nov 28 2026, about 5:05 pm, by the experiment agent on `command-format-study`, after reading
`origin/cursor/hexashell-baseline-6294` (commit 232bef5). Nothing on either branch has been overwritten. Adi decides
which version of each file to keep; this note gives the differences and a recommendation.

## 1. run_skill patch

| | William: `agent/hexashell/patches/run_skill_stub.patch` + `add_run_skill_prompt.sh` | Ours: `setup/patches/hexashell_run_skill.patch` + `apply_hexashell_run_skill.sh` |
|---|---|---|
| What it does | Stub: holds the arm still through `Robot.wait` for `max_steps` | Runs our trained policy: renders the policy's cameras at 256, builds the 16-number state, gets 16 x 12 chunks from a policy service in our `dem` env, plays 8 per chunk through `CasaSim.step`; matched our own eval bit for bit (OpenDrawer seeds 1000-1009, 9/10 both) |
| Signature the model calls | `robot.run_skill(instruction, max_steps, *, skill, object, target, source, direction, max_seconds)`; the keywords are accepted and ignored | `robot.run_skill(skill, *, object, target, source, direction, instruction, max_seconds)`; `object` and `target` take a name plus a pixel (`{'name','camera','uv'}`, lifted with HexaShell's own `spot`) or `{'name','xyz'}` |
| Budget | `max_steps` (control steps), plus optional `max_seconds` | `max_seconds` (cap 30 s) |
| Switch | `HEXASHELL_RUN_SKILL=1`, read at import | `$RUA_POLICY_SOCKET` set (server env file or environment) |
| Prompt | `03_api.runskill.md`: one row after the `robot.wait` row | `03_api.skill.md`: one row in the motion table and one printed example of `Skill`, through HexaShell's `<part>.<variant>.md` mechanism |
| What `robot` prints | Adds `, run_skill` to `Robot.__repr__` when the switch is on | `Robot.__repr__` unchanged |
| Result | `Skill` line with wall seconds and new left, right, wrist pictures; "stopped before its time limit" when the checker ends the episode, no "success" word | `Skill` with skill, words, reason, steps, wall and model seconds, points, cams, steps left; final left and right pictures; success logged to the record only (`grading_only`) |
| Host bookkeeping after the call | none (the stub does not move) | resets gripper goal, holding state, slip state and last asked angles; `settle_controller` so HexaShell's arm controller holds where the policy left the arm |
| Base | HexaShell 0a2099b | made on 914d482 plus our target-split patch; being re-checked on 0a2099b now |

**Recommendation: one patch with William's interface and our backend.**
- Keep William's call surface: `robot.run_skill(instruction, max_steps, ...)`, the `HEXASHELL_RUN_SKILL=1` switch, his prompt row and his `Robot.__repr__` change. A sentence first is what our best policy reads (sentence format, 51.2% over 18 tasks), steps match HexaShell's own budget, and William owns the agent side.
- Replace the stub's `Server.op_run_skill` body with our loop (`policy.hexashell_tool.casa.run_on_casa` plus `settle_controller`), which his notes already name as the place for it. Keep our host bookkeeping after the call, since the real policy moves the arm and gripper.
- Keep our optional structured fields and pixel lifting behind his keywords (`object=`, `target=` as name plus pixel), used only by point-format checkpoints.
- Require `$RUA_POLICY_SOCKET` as well when the switch is on, and refuse with a clear message if the service is down.
- Today's like-for-like run (Adi, Nov 28) uses **our** patch as it is, on William's commits, split, seeds, model and limits, so its numbers do not wait for this merge. If the merged patch is adopted, the prompt changes, so (c) would be rerun.

## 2. docs/hexashell_changes.md

- William's version: section 1, the baseline job and CSV writer (new files, not HexaShell edits); the run_skill stub; "Planned": move HexaShell's vendored RoboCasa from b4684e6 to our pin 425684d (16 commits ahead), and log wall-clock with LLM time; "Not a change": using the upstream adapter, `config/benches.yml` values (reasoning_effort high, skills false), model set by `HEXASHELL_MODEL`.
- Ours: section 1, the target-split patch (matches our eval scenes 15 of 15); section 2, run_skill with the policy backend (table of files above), what runs where, limits.
- **Recommendation:** one file with both, by topic: (1) baseline job and CSV (William), (2) target split (ours), (3) run_skill (the merged patch above, replacing both current run_skill sections), (4) Planned (William's RoboCasa move and wall-clock note), (5) Not a change (William's). Nothing in either is wrong; they cover different changes.

## 3. docs/STATUS.md

- William's version: updates the Nov 26 file with his running job (34976585), the agent-track next steps, the Yale idle-GPU cancellation and the ticket.
- Ours: rewritten since Nov 26 (policy results, the format study, the 18-task run, the two tracks, what is running on our side).
- **Recommendation:** keep ours as the base and add William's lines under "Running" (his job, resubmit note) and a short "Agent track (William)" block pointing to `docs/hexashell_baseline.md`. His Nov 26 "Blocked" edits (Bouchet account, SAM 3 GPU) are already resolved in ours.

## 4. Things we need from William
1. **Read access to the episode records.** `/home/wpg7/HexaShell/results/baseline/` is not readable from Adi's account (permission denied), so the failure analysis of the 7 OpenDrawer episodes (where the arm ends, what the model tries, why it runs out) cannot be written yet. Either copy `results/baseline/` to `/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/runs/hexashell_baseline/` or open group read on it.
2. **The split.** His baseline runs pretrain on RoboCasa b4684e6; our policy is trained and scored on the target split at 425684d. Today we match his pretrain setup exactly. For the paper's main table we suggest also running agent alone on the target split with our `setup/patches/hexashell_target_split.patch` (Adi decides; `docs/decisions_needed.md` item 9).
3. **Idle-GPU cancellations.** Our agent plus policy job has the same exposure (SAM 3 on the GPU, waiting on the hosted model). If YCRC answers the ticket, we would like the same answer.
4. **The agent-alone CSV.** Adi wants the agent-alone row from William's own job script and `records_to_csv.py`, so both sides share one format. Our agent-plus-policy and policy-alone runs use the same writer. His CSV is written to his home (`results/2026-11-27_agent_only_pretrain_n10.csv`), which we cannot read either; please copy it to `/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness/results/` when it exists. His records already carry `seconds` (wall clock), turn count as `llm_calls`, and prompt and completion tokens, so no extra columns are needed.
5. **Idle-GPU cancellations, our side too.** YCRC cancelled our agent-plus-policy job 35061326 for the same reason as yours (0% GPU while waiting on the hosted model; the GPU only hosts SAM 3). We are moving our runs to CPU nodes with SAM 3 on CPU (same weights, slower segment calls). The same may work for your baseline instead of resubmitting every hour; we will share the latency numbers.
6. **Share the endpoint slots (draft for Adi to send; not sent).** "Hi William, our jobs and your baseline all call Yale's Flash-Next endpoint. When 40 of our jobs ran at once on Nov 29 the endpoint answered HTTP 429 on 29 to 46% of episodes, so we now keep at most 4 requests in flight across all our jobs with a lock-folder semaphore: `/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/runs/ycrc_slots/slot0..slot3`. A job takes a slot with `mkdir` and removes it when done. Could your baseline job hold one slot too? After `module load ycrc-llm`, add: `export ROOT=/nfs/roberts/project/pi_dr877/ak3288/apollo-lab; source $ROOT/rua-harness/policy/slurm/llm_slots.sh; llm_slot_hold`. It waits for a free slot, holds it for the whole job (heartbeat every minute), and frees it on exit. Details: rua-harness `docs/vlm_commander.md`, 'Sharing Yale's endpoint'. Our HexaShell agent-plus-policy jobs do this from Nov 29 evening. (Your account needs write access to that folder; we would open it.)"

## Draft for Adi to send (Dec 2, late): LIBERO 14/30, what we need to match it
Adi relayed your LIBERO agent-alone result: 14/30 (bowl onto plate 3/10, open middle drawer 2/10, soup into basket 9/10), HexaShell with the same Qwen model. We will run policy alone and agent + policy on the same three tasks and seeds. To match exactly, could you send:
1. The exact HexaShell task names (e.g. `libero_goal_t?`, `libero_object_t0`), and whether these were the plain suites or a LIBERO-PRO perturbation (`_lan`, `_object`, `_swap`, `_task`).
2. The 10 seeds per task (HexaShell maps seed to initial state as seed % 50), the step budget, and the reply/time limits.
3. The Qwen model id and endpoint (Yale ycrc-llm or self-hosted), and whether skills were on (`skills=yes`).
4. The results folder, readable by group pi_dr877 (or copied to $PROJ/apollo-lab/runs/hexashell_libero/), so we can check per-episode outcomes.
Note for us: HexaShell's LIBERO port runs LIBERO-PRO on robosuite 1.5; our LIBERO policy env is standard LIBERO on robosuite 1.4.1. Same init states should give the same scenes; we will check images side by side before comparing numbers.
