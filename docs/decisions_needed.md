# Decisions only Adi can make

Each with the options, the evidence so far, and a recommendation. Updated through the night.

## 1. HexaShell already runs on RoboCasa. Does William still port it? (new, Nov 27 00:30)
**Finding.** The public HexaShell repo (https://github.com/HexaFuture/HexaShell, commit `914d482`, Nov 25) now contains a full RoboCasa port (`hexashell/benches/robocasa/`: sim, host, control, protocol), written per-task skills for all 50 RoboCasa365 tasks (`skills/robocasa/*.md`), and results: 59.3% without skills and 85.6% with skills on RoboCasa365 (1,500 episodes, pretrain50 split, test seeds 20 to 49), #1 on the leaderboard as of Nov 1. Its RoboCasa is 1.0.1 at `b4684e6` with patches (ours: `425684d`, unpatched); robosuite `5ce6643` matches ours; MuJoCo 3.3.1 and numpy 2.2.5 match; it runs CPython 3.12 and cameras at 512 x 512. `docs/agent_port_spec.md` assumes the repo "has the 14 tools but not the harness"; that is no longer true. I read the README and listed the files; I did not run it.
**Options.**
- A. William uses HexaShell's own RoboCasa port as the agent-alone baseline and adds `run_skill` as a 15th call. Saves most of his port work; the baseline is the published system.
- B. William continues his own port (as specified). Costs days; differences from the published port need explaining.
- C. Use HexaShell's published numbers only. Not comparable (different split, seeds, skills).
**Recommendation: A.** Run HexaShell's port unchanged on our split and seeds (target split, atomic-seen 18 tasks), with and without skills, and add `run_skill` through its tool mechanism. Check its RoboCasa patches do not change success checks. William should read `hexashell/benches/robocasa/` first.
**Also affects the claim:** an agent with general tools already reaches 59 to 86% on RoboCasa365. The policy's value has to show as time and tokens at similar success, or as success on tasks where the agent's motion tools fail.

## 2. run_skill stops on the simulator's success check
The policy has no learned "done" output. `policy/run_skill.py` stops when `env._check_success()` turns true and hides that flag from the agent (`grading_only`). This leaks a little ground truth (the skill ends early when it succeeds). Options: keep it for now and train a done head (backlog), or run each skill to its time limit. **Recommendation:** keep it for the weekend run, report it, train a done head next week.

## 3. Cameras for the policy
The plan says left and right agent views; the DEM README example uses a scene camera plus the wrist. Run 5 (left + wrist) answers this on the smoke tasks by about 05:00. **Recommendation:** decide from run 1 vs run 5 at 20k steps.

## 4. Which claim the paper makes
Not chosen. Evidence will come from F4/F6 (formats with perfect commands) and Part V (agent-written commands). Keep all options open until those exist.

## 5. Which planner LLM runs the RPent (Harness VLA) baseline (new, Nov 27 01:00)
**Finding.** RPent is installed on Bouchet (`envs/rpent`), the RLDX-1 VLA weights are downloaded (public, not gated, RLWRLD non-commercial license), and its RoboCasa simulator checks pass on a gpu_devel GPU. SAM 3 is gated but RoboCasa does not use it. The only missing piece for a logged episode is a planner LLM, and every option either costs money or needs a terms check. Details: `docs/rpent_notes.md`.
**Options.**
- A. Codex with Adi's ChatGPT plan login (`codex login --device-auth` on Bouchet, `CODEX_HOME` in project space). Matches RPent's reference planner (Codex, GPT-5.5, xhigh). Adi must check that the plan terms and rate limits allow unattended harness runs (180 atomic runs, up to 100 tool calls each).
- B. A paid API key (OpenAI, Anthropic or Gemini) in `.env` on the cluster. Clear terms, costs per token. Needs a budget: start with 1 episode, then the 3 smoke tasks.
- C. Claude Code with Adi's claude.ai login. The Agent SDK docs say claude.ai login is not allowed for agents built on the SDK without approval. Not recommended.
- D. A local open model behind vLLM (free). Needs a second GPU and environment, and the result does not match published numbers.
**Recommendation: A if the plan terms allow it, else B with a small budget.** Run the no-LLM VLA check first (fix two stale lines in RPent's test, one gpu_devel job), then one OpenDrawer seed 1 episode.

## 6. Our evaluation's scenes are not fully reproducible (new, Nov 27 17:10) (RESOLVED Nov 27, 17:25)
Done at Adi's request: HexaShell's `dict.fromkeys` fix is applied at runtime in `policy/sim.py` via `policy/determinism.py`, on by default. It did not change the gate score (OpenDrawer 21/50 with the fix vs 22/50 without; `docs/research_journal.md`, 17:26). Evals before about 17:25 ran without it.

## 6. Move the experiment session to Bouchet (backlog 9, Sat Nov 28)
Everything that needs no login is done and tested (`setup/agent_session_README.md`). Three steps need you:
1. Log in to Claude once on an agent node (subscription login, not an API key): `ssh bouchet`, `salloc -p agent --mem=4G -t 0:30:00`, `module load claude`, `cd /nfs/roberts/project/pi_dr877/ak3288/apollo-lab/rua-harness-git`, `claude`, follow the login URL, `/exit`, `exit`.
2. Choose how commits reach GitHub. **Recommendation: A**, a write deploy key for this repo made on Bouchet, plus branch protection on `main` (it has none now). B: no push from Bouchet; pull from the Mac. Exact commands in the README. Note that A pushes from the job, outside the YCRC sandbox, so YCRC's "ask before git push" prompt does not apply to those pushes.
3. Stop the Mac session, then `sbatch --export=ALL,AGENT_PUSH=1 setup/agent_session.sbatch` from the clone. Attach with `ssh -t $(squeue -u ak3288 -n claude_agent -h -o %N) tmux attach -t claude`.
Limits to know: YCRC's module denies `scancel` (the session cannot cancel jobs) and asks before `rsync`, `tmux`, `kill`, `git push`; an unanswered ask pauses the session. The agent partition allows 2 running jobs and the watcher uses one.

## 7. Running the Claude experiment session on Bouchet (new, Nov 28)
Everything is built and tested except two steps that need Adi's login: the Claude login on Bouchet and the GitHub push method (deploy key recommended, with branch protection on main). Commands: `setup/agent_session_README.md`. Notes: YCRC's module denies `scancel` and asks before rsync/ssh/tmux/kill/git push (an unanswered ask pauses the session). Terms caveat from the research session: Anthropic's consumer terms restrict automated use except via API key or explicit permission; the current Mac session runs on the subscription too. **Recommendation:** do the two login steps, and decide the terms question (subscription with permission, or an API key, which costs money).

## 8. Lab facts for the real robot (needed for the Dec 15 xArm run; new Nov 28)
Only Adi can ask Xiatao. Questions (from docs/sim_to_real.md sections 4 and 5): which arm and gripper; fixed or mobile base; which camera(s), where mounted, and whether one gives depth; control interface and rate; compute next to the robot; who supervises over break. **Recommendation:** send these this week; without them the stand-in simulator, training data and control bridge cannot start. A draft message can go in docs/weekly_update_draft.md if useful.

## 9. System benchmark split: pretrain (William's baseline) vs target (our policy's training and eval split) (new Nov 28)
William's agent-alone baseline runs RoboCasa's pretrain split on HexaShell's RoboCasa commit b4684e6. Our policy is trained on target-split demos and scored on target kitchens at 425684d. Matching his setup exactly (your instruction) means scoring the policy on pretrain kitchens, which are out of its training distribution, so policy alone and agent plus policy may look worse than on target. **Running now:** all three conditions on pretrain, seeds 1000-1009, 3 tasks, as he set them. **Recommendation:** also have William rerun agent alone on the target split (our patch setup/patches/hexashell_target_split.patch matches our eval 15 of 15), so the paper's system table is on the split the policy was built for; report pretrain as the transfer row. Needs William, so it is yours to ask.
## 10. Endpoint for agent plus policy: Yale's hosted Qwen3.8-Flash-Next (ycrc-llm) (new Nov 28)
William uses Yale's hosted endpoint (no billing). For an exact match I use the same endpoint and settings (reasoning high) for condition (c). Self-hosting stays as a fallback. Override if you want (c) on our self-hosted server instead (thinking settings would then differ from his).

## 11. Frontier gate 1: count decided episodes or all episodes? (new Nov 29, 04:10)
Twin conflict test, tw_points_2d at 20k, 3 seeds, point on the twin: it went to the twin in 45 of the 52 episodes that reached either copy (86.5% [75, 93]; seeds 91/79/88%), but 98 of 150 episodes reached neither copy, so 30% [23, 38] of all episodes. **Recommendation:** define gate 1 as "of the episodes where the policy commits to a copy (reaches within 5 cm), the share that goes to the pointed copy", which is the question the gate asks (does the point decide the referent), and report the commit rate beside it. On that definition gate 1 passes on these checkpoints; a swapped-role twin test (twin on the demo path) is being built to rule out a placement artifact before it counts. Gate 3 (composite) is still open, so no frontier request yet either way.
- **Update Nov 29 05:25 (item 11):** the swapped-role test (twin on the demo path, true target moved off it) rules out the placement artifact. points_2d (3 seeds) went to the commanded copy in 51 of 56 committed episodes (91% [81, 96]); all episodes: 34% to the target. Sentence formats went to the on-path twin 112/300 and the target 10/300. So on the "committed episodes" definition gate 1 passes in both twin tests (87% and 91%); on the all-episodes definition it fails (30%, 34%), because about half of episodes reach neither copy. The recommendation stands; your call.
