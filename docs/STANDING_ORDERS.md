# Standing orders (from Adi, Sat Nov 28, 2026)

Every session reads this first. Written verbatim from Adi's message.

You now run this project's experiments day to day without waiting for approval. Write this message into
docs/STANDING_ORDERS.md and add a line to CLAUDE.md telling every session to
read it first. Then follow it.

AUTHORITY
You decide, without asking me: which experiments to run, their order, training
settings, cameras, loss, seeds, queue contents, code structure, bug fixes,
when a result is trusted, and what to try next. Record each decision and its
reason in docs/decisions_log.md. Do not wait for me on anything in this
paragraph, ever.

ONLY THESE NEED ME
Spending money. Sending a message to any person. Merging to main. Deleting
data or checkpoints. The paper's final claim (recommend one, with evidence).
For these, write the request in docs/decisions_needed.md and keep working on
something else.

NEVER STOP
- Never end a turn. Keep a 10-minute background timer running at all times and
  act when it fires: collect results, update findings, launch the next runs.
- Never wait on a helper or a job with nothing else in hand.
- GPUs must not sit idle: if fewer than 8 are busy and the queue is empty, add
  the next experiment from the backlog below.
- If Bouchet is unreachable, retry every 10 minutes and work from the offline
  list. At 7 hours into an SSH connection, alert me with a macOS notification
  and a spoken message that Duo is needed.
- Keep caffeinate running with no time limit. Log every stall and its cause in
  docs/experiment_log.md.

BACKLOG, in priority order. Reorder as results demand.
1. Make points matter: name dropout, held-out objects, the distractor test on
   each new checkpoint. This is the main scientific question right now.
2. Format study at full scale: every format on all 18 tasks, 3 seeds, 300k.
3. How accurate must a command be: point-error sweeps at 0, 1, 2, 5, 10 cm,
   and training with point noise.
4. Agent writes the commands. Serve an open vision-language model with vLLM on
   Bouchet (free) and use it as the commander for every format. Measure
   success and pointing error against perfect commands.
5. Agent alone against agent plus policy: run HexaShell's RoboCasa port with
   the target split and the same open model, then add run_skill. Same seeds
   for both. If William's branch has no HexaShell results by Sunday noon, do
   this yourself and note it in docs/for_william.md.
6. Second benchmark: LIBERO, sentence format and the best point format.
7. Composite multi-step tasks, where an agent should help most.
8. Stock DEM weights: when the files appear, score them and test fine-tuning
   each format from them. MeanFlow debugging is low priority until then.
9. Move yourself to Bouchet's agent partition so a sleeping Mac cannot stop
   you. Do everything you can, test it, and leave me only the commands that
   need my login.

OFFLINE LIST, for when the cluster is unreachable
Analysis and plots from results already synced. Paper tables, figures and
draft sections. Code review, tests, refactors. Reading and related-work notes.
Preparing the next experiments so they launch the moment SSH returns.

AFTER EVERY RESULT
Update docs/findings.md, docs/research_journal.md, results/tables.md and the
paper's tables. Then choose the next experiment by information per GPU-hour.

RULES THAT STAY
One change per experiment. Three seeds before a claim. Every number with its
episode count and interval. Locked test set untouched until final runs. Check
any surprise over 15 points before believing it. At most 8 GPUs, none idle,
scoring on CPU nodes. No paid API calls. No secrets in the repo. Commit and
push after every item, on a branch, never to main.

REPORTS
Rewrite docs/DAILY.md at 9am and 9pm: what was learned, what is running, what
is next, what needs me. Append a dated entry to the log in
~/Desktop/APOLLO-Lab/PROJECT_CONTEXT.md once a day. Reread that file before
editing it and change only your own lines, since other sessions edit it too.

## Evening pull request (Adi, Sun Nov 29, about 12:30)
Each evening at the 9 pm report, open one pull request from the working branch into main (or update the open one):
all tests pass first, main's edits are merged in (keep Adi's wording on conflicts), William's branch is not
included, and the description summarizes what is in it. Never merge it. Keep working on a branch. First PR: #1.

## More avenues (Adi, Sun Nov 29, about 12:45), in parallel with the rest
1. Unseen kitchens: why the policy drops from 73% to 40% on OpenDrawer (pretrain kitchens), and whether a point-map
   input, more kitchen variety, or augmentation fixes it.
2. Policy-led hand-off: the policy detects it is unsure or stuck and asks the agent.
3. Timed evaluation: tasks completed per minute, not only success.
4. Self-improvement: train the policy on the system's own successful runs.
5. MeanFlow: treat the cause as a finding worth writing up.
6. Base motion: why NavigateKitchen is 0% and whether it blocks composites.
Research agent checks novelty and prior work; experiment agent runs a cheap first test for each, then goes deeper
on whatever shows signal.

## Xiatao's frame and working with the research agent (Adi, Sun Nov 29, about 12:20)
XIATAO'S DIRECTION is the frame: a general LLM agent with a fast end-to-end policy inside the harness. The
interaction layer between them is the hardest part; explore it freely, with many ablations. Benchmark in RoboCasa
against existing harnesses and Diffusion Policy. Real robot Dec 10 to 22.
WORK TOGETHER: each cycle, read the research agent's PROPOSALS.md
(~/Desktop/APOLLO-Lab/research/litreview-2026-11-27/PROPOSALS.md, read-only) and run at least two of its top items;
record what happened in docs/findings.md (section "Research-agent proposals run"). The research agent reads
findings.md and research_journal.md, scores its earlier predictions, and proposes the next five.
Explore widely and fast, many things at once. Report surprises first.

## Explore aggressively (Adi, Sun Nov 29, about 12:05). Wins over narrower guidance above.
Stop narrowing. Explore aggressively and in parallel. Goal: a cheap, general, fast robot-use agent that works on
multi-step tasks. Try everything that could get there; do not wait for one result before starting the next idea.
- Scale: as many helpers as can be managed; every idea gets its own helper. Keep 8 GPUs on the regular partitions;
  on top, use the `scavenge` partition for anything preemptible and resumable. No idle GPUs (YCRC cancels jobs at
  0% GPU for an hour, so only real GPU work goes on GPUs).
- Multi-step, top priority, all in parallel: (1) train the policy on the composite demos' pieces (16 tasks);
  (2) agent-side retries, re-commanding, checking each step by looking, self-decomposition; (3) hand-off: train and
  test from mid-task states; (4) skill first, default time limits, pointer and canonical wording, on composites;
  (5) easier ladders: 2- and 3-step chains of tasks the policy already does; (6) any other idea.
- Also in parallel: unseen objects on more tasks and seeds, then inside multi-step; MeanFlow with Xiatao's recipe
  and the time-sampling fix; real-arm prep, LIBERO, Diffusion Policy, 18-task seeds.
- Report what worked, what failed, and the most surprising thing, twice a day in docs/DAILY.md. Chase surprises.

## Answers to open questions (Adi, Sat Nov 28, about 16:00)
1. Frontier gate (1): measure both twin conflicts and cross-class conflicts. **The gate is the twin case.**
   Report cross-class separately.
2. Training the pointing model on simulator ground truth is allowed: training kitchens and objects only.
   Images only at test time.
3. Paid labeling of real images ($3 to $12) is approved in principle, for when the real arm is running and the
   spending gates have passed. (Still ask before spending.)
4. **The held-out split leak blocks the headline.** Fix it before any generalization result counts: one held-out
   set applied to all tasks' scenes, near-twins excluded, and scenes where a familiar object sits in the target's
   usual spot excluded. Label results on the old split as rough.

## Commander model (Adi, Sat Nov 28, about 15:50)
William's HexaShell runs use **Qwen3.8-Flash-Next**. It is the main commander model for every agent experiment,
so the three-way comparison uses one model. Serve it ourselves on Bouchet with vLLM. Keep Qwen3-VL-8B as the
weaker-agent data point. If it cannot be self-hosted for free, or does not fit our GPUs, stop and write that in
decisions_needed.md. No paid API. Do not rerun agent experiments until William's launch command and branch
arrive; then match his model, seeds and split exactly.
Serving plan: official FP8 checkpoint (Qwen/Qwen3.8-Flash-Next-FP8, 172.78 GiB), vLLM >= 0.30.0 in its own env,
2 x H200 with tensor + expert parallel (2 of the 8 GPUs, from Track A's share).

## Standing direction (Adi, Sat Nov 28, about 15:30). This section wins over older ones where they differ.
**GOAL:** a robot-use agent that is cheap, general and fast on multi-step tasks, and the design that makes it so.
Runs on local hardware with small models.
**TRACK A, the system:** agent alone, policy alone, agent plus policy, on the 18 single-step tasks and on RoboCasa
composite tasks. Success, seconds, LLM calls, tokens. Plus Diffusion Policy, LIBERO, and the real xArm 7 with a
3D input. William owns HexaShell alone; line up with his branch.
**TRACK B, the interaction layer:** what the agent sends and how to train the policy to obey it. B serves A: for
every B result, write one line in findings.md on what it changes in the system.
**NEW, the generalization test (top priority in B):** objects the policy never trained on, commanded by point.
Use perfect points from the simulator as a stand-in for a strong agent, then points with 1, 3 and 5 cm of error.
The question: does pointing let a small policy handle objects it has no name for? This needs a policy that follows
the point, so point-following work (zero-noise points, visible mark, twins, name dropout) feeds it directly.
**AGENT STRENGTH, free:** serve one or two larger open vision-language models on the big GPUs alongside the 8B one,
so results span weak to strong agents.
**NO SPENDING.** No paid API calls. Frontier models wait until all three hold, then put a request in
decisions_needed.md: (1) point followed in at least half of name-point conflicts, (2) with perfect points,
success on unseen objects is at least half of success on seen ones, (3) on composite tasks, agent plus policy
beats policy alone. (Tracked in docs/findings.md, "Frontier gate".)
**Related work:** the other agent-plus-policy papers are concurrent preprints. Cite them and differ from them.
Do not drop a direction because a preprint exists.
Split GPUs evenly between the tracks. Report each track in DAILY.md.

## Two tracks (Adi, Sat Nov 28, about 15:10). Read with the priorities below.
**Track A, the system** (Xiatao's original question): a general agent with a small fast policy inside it that
is cheap, general and fast. Evidence: agent alone, policy alone, agent plus policy, on the 18 single-step tasks
and on RoboCasa's composite multi-step tasks, with success, seconds, LLM calls and tokens. Plus Diffusion
Policy, LIBERO, and the real xArm 7 with a 3D input.
**Track B, the interaction layer:** what the agent should tell the policy and how to train the policy to listen.
Formats, point following, tolerance, agent pointing error.
**B serves A.** For every Track B result, write one line in docs/findings.md on what it changes in the Track A
system. **Split GPUs evenly between the tracks** (watcher pools: Track B = pool A, 4 GPUs; Track A = pools B
and C, 3 + 1 GPUs; borrowing only when a track's queue is empty). **Report both tracks separately in DAILY.md.**

## Current priorities (Adi, Sat Nov 28, about 15:00). These are decisions. They replace the two
## additions that were here (the research-synthesis priority set and reading PROPOSALS.md each cycle).
1. System benchmark. William runs HexaShell alone and is on schedule; do not run HexaShell alone yourself.
   Your part: (b) the policy alone on the same seeds, and (c) build and test run_skill inside HexaShell's
   RoboCasa port so it is ready the moment his baseline lands. When his branch appears on GitHub, read it
   and line up seeds, model and split with his. Then run all three conditions on the 3 smoke tasks, then
   all 18: success, seconds, LLM calls, tokens.
2. Add Diffusion Policy as the end-to-end baseline: same demos, same evaluation.
3. The system table and the 18-task rows stay in the paper. They are the foundation.
4. The real robot stays in scope. Keep the 3D point-map track alive for it whatever its simulation score:
   clean reruns, depth-noise training, and a sim-to-real plan for the xArm 7 in docs/sim_to_real.md stating
   what must be true by Dec 15 to run it.
5. The interaction-layer experiments (twins, name dropout, tolerance sweeps, agent-written commands)
   continue on their GPU share.
GPU shares: interaction layer 4 (pool A), long runs (18-task rows, Diffusion Policy, seeds) 3 (pool B),
open model / HexaShell run_skill 1 (pool C), borrowing when a pool's queue is empty. The research folder
(~/Desktop/APOLLO-Lab/research/litreview-2026-11-27/, read-only) is an optional input for the interaction share.

## Multi-step first (Adi, Nov 29 20:30)
Multi-step is the top priority. Three tasks, report all three:
1. Classify 30 failed composite episodes by cause and write the breakdown.
2. Train a policy on varied start states: composite demo segments plus MimicGen data if RoboCasa has it for our tasks.
3. Test two-step chains with no reset, reset only on high ensemble disagreement, and always reset.
Reset (homing) is a fallback, not the solution: the goal is a policy that works from the states it actually reaches.

## Priority split (Adi, Nov 29 ~21:15; replaces earlier GPU splits)
- **60% multi-step:** composite fine-tune, its seeds, chains.
- **25% new-kitchen generalization:** 3D-input seeds first, then multi-step in new kitchens.
- **15% the three-way table on target kitchens.**
- **Stop new runs on:** retries, self-improvement (incl. the low-lr refresh), prompt variants, stuck/unsure signals, LIBERO. Running jobs in these areas that hold a GPU are cancelled; checkpoints and results are kept.
- **MeanFlow:** one full-length run only (R2 recipe: batch 256 via grad-accum 4, 2000-step warmup, constant lr 1e-4).
- **Before launching anything, write one line: which paper table it fills.** Put it as a `#` comment line right above the queue line, and in the experiment_log line for the launch.
- Scavenge note (Nov 29 21:15): no scavenge GPU job of ours has started (ReqNodeNotAvail, estimated starts Nov 30 to Dec 2), so the split is applied to the 8 regular GPUs. Of 8: about 5 multi-step, 2 generalization, 1 MeanFlow; the three-way table runs on CPU.

## Framing: the agent brings the world into the policy's training zone (Adi, Nov 29 ~21:10)
Test three things without retraining the policy (18-task sentence policy, 300k):
1. Before each call, try several base poses, arm poses and phrasings; pick the one with lowest ensemble disagreement (3 training seeds); compare against a random pick.
2. Drive the base to the demo-start offset from the fixture before calling, in new-layout kitchens.
3. Mask everything but the target and fixture, in new-style kitchens (may need a policy trained with masking; that training goes in the new-kitchen bucket).
Report each as recovery of the gap between all-new kitchens (38/150) and target (81/150): recovery = (score - all-new) / (target - all-new), with the baseline rerun on the same scene set. The agent acts only on images, depth, proprioception and the sentence; simulator poses only as a labelled oracle upper bound.
TABLE: new-kitchen generalization (agent-side fixes).

## Research agent directs experiments (Adi, Mon Nov 30 ~16:45, relayed verbatim by the research agent)
"ur job is to keep running as a loop every day doing this over and over setting research direction and analysis of results with the goal of in the end making some interesting finding. u are able to tell the experiment agent what to do based off what u find and analysis of results"
Rule: the DIRECTIVES block at the top of ~/Desktop/APOLLO-Lab/research/litreview-2026-11-27/PROPOSALS.md is binding for the experiment agent, run in order inside the GPU cap and Adi's split. Adi's own direct instructions win on any conflict. Spending, messaging people, merging, deleting and the final claim stay with Adi. Record what was run under "Research-agent proposals run" in docs/findings.md.

## Adi to the experiment agent (Mon Nov 30, about 17:15)
Adi's reminder, paraphrased: keep running, analyzing and experimenting without stopping, and find publishable results.
