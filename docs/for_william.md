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
