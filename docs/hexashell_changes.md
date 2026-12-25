# Changes from the original HexaShell

Every change we make to HexaShell (https://github.com/HexaFuture/HexaShell). Base commit for all of
them: `914d482` (Nov 25 2026). Each change lives as a patch file in `setup/patches/`, so the HexaShell
checkout stays a clean clone plus `git apply`.

Checkouts: `~/apollo-lab/HexaShell` (Mac) and `/nfs/roberts/project/pi_dr877/ak3288/apollo-lab/HexaShell`
(Bouchet), both at `914d482` with submodules `third_party/robocasa` (`b4684e6`) and
`third_party/robosuite` (`5ce6643`).

## 1. `target` split for the RoboCasa bench (Nov 27 2026)

**Why.** HexaShell's RoboCasa bench only has the pretraining kitchens (`pretrain50`, `pretrain`). Our
policy is trained and evaluated on RoboCasa's target split. To compare agent alone with agent plus
policy on the same scenes, HexaShell must build the scenes that `policy/eval.py` builds for the same
task and seed.

**Patch.** `setup/patches/hexashell_target_split.patch` (`git diff 914d482 -- hexashell`). Apply with
`bash setup/patches/apply_hexashell_target_split.sh [HEXASHELL_DIR]` (idempotent; checks the base).
Use with `python -m hexashell.benches.run --bench robocasa --split target --task T --seed S`
(or `HEXASHELL_ROBOCASA_SPLIT=target`).

**What changed.**

| file | change |
|---|---|
| `hexashell/benches/robocasa/protocol.py` | `SPLITS` gains `"target"`; new `TARGET_SCENES` = (1, 1) to (10, 10) and `TARGET_CLUTTER_MODE = 1`; docstring |
| `hexashell/benches/robocasa/sim.py` | `make(split="target")` builds the env with the target datasets' env kwargs: `layout_and_style_ids` (1, 1)..(10, 10), `obj_instance_split="target"`, `clutter_mode=1`, and the datasets' HYBRID_MOBILE_BASE controller config (`TARGET_CONTROLLER`, copied from `extras/dataset_meta.json`; differs from robosuite's PandaOmron default only in `composite_controller_specific_configs`). `reset` is unchanged: for `target`, as for `pretrain`, the seed draws the kitchen through `env.rng = default_rng(seed)` |
| `hexashell/benches/run.py` | `--split` help text and docstring list `target` |

The existing splits are untouched: `pretrain50` and `pretrain` take the same code paths with the same
arguments as before.

**Seeding.** HexaShell's reset does `env.seed = seed; env.rng = default_rng(seed); np.random.seed(seed)`
and runs `env.reset()` with unseeded `np.random.default_rng()` calls redirected to a seeded side stream.
Ours does only `env.rng = default_rng(seed); env.reset()`. The extra steps do not touch `env.rng`, so the
scene draws are the same; they only make fallbacks reproducible.

**Differences that remain (not part of the patch).**
- Cameras: HexaShell renders left, right and wrist at 512 on demand (`use_camera_obs=False`); our eval
  uses 256 camera observations. Neither touches scene sampling.
- RoboCasa: HexaShell runs `b4684e6` with its patches (`scripts/patches/robocasa.patch`). `b4684e6` is
  an ancestor of our `425684d`. Between them the `robocasa/` package differs only in
  `composite/setting_the_table/arrange_drinkware.py` (more excluded layouts), `models/fixtures/sink.py`
  (`check_obj_under_water` removed), and new subtask-labeling code. None of it is used by the 18 atomic
  tasks. HexaShell's asset-path and temp-file patches do not touch sampling. Its determinism patch does
  (see the check below).

**Benchmark clone (Nov 29 2026, evening).** For condition (b) and (c) runs on William's target seeds
(his job 35105082), the same patch is applied to `$PROJ/apollo-lab/HexaShell_bench` (HexaShell 0a2099b, William's
setup) by `setup/patches/apply_hexashell_bench.sh` (`git apply --check` passed first; no HexaShell job of ours was
running). It touches only protocol.py, sim.py and run.py, none of which the run_skill, prompt or SAM 3 patches
touch. William's own tree carries the same text in protocol.py and sim.py. The pretrain split takes the same code
path as before, so earlier pretrain rows are unaffected.

**Check.** `policy/hexashell_target_check.py` dumps, for each (task, seed), layout and style ids, the
ep_meta objects (name, category, model), fixture refs, instruction, every object's initial position,
the robot base position and the task's target part (`simlib.truth`), from both sides, and compares
them (positions to 0.1 mm). Results: `docs/hexashell_target_check.md`.

## 2. `run_skill`: our trained policy as a robot call (Nov 28 2026)

**Why.** Condition (c) of the system benchmark (`docs/system_benchmark.md`) is HexaShell's agent with our
policy as one more robot call. Agent alone and agent plus policy must run through the same HexaShell code,
scenes and step budget, so the policy goes inside HexaShell's RoboCasa port rather than in a separate loop.

**Patch.** `setup/patches/hexashell_run_skill.patch`, made on top of `hexashell_target_split.patch`
(`git diff` from 914d482 + target split). Apply both with
`bash setup/patches/apply_hexashell_run_skill.sh [HEXASHELL_DIR]` (idempotent; applies the target split
first). Applied on the Mac clone and on Bouchet (Nov 28).

**What changed.**

| file | change |
|---|---|
| `hexashell/benches/robocasa/proxy.py` | `Robot.run_skill(skill, *, object, target, source, direction, instruction, max_seconds)` with its docstring (what `help(robot.run_skill)` prints). `Robot.__repr__` is unchanged, so an agent-alone run on the patched code prints the same `robot` |
| `hexashell/benches/results.py` | `Skill` result (skill, words, reason, steps, seconds, points, cams, notes, steps_left) and `SKILL_STOPS`; prints like `Waited` / `Move`. It lives in a results module because the worker unpickles only those (`kernel/wire.py`) |
| `hexashell/benches/robocasa/host.py` | `PUBLIC += ("run_skill",)`; `CasaHost._run_skill`: checks the refs, lifts a pixel `{'name', 'camera', 'uv'}` to a start-frame point with HexaShell's own `spot` (as `robot.to_world` does, on its 512 depth views) or takes `{'name', 'xyz'}`, sends the call to the server, then resets what the host knows of the grasp (gripper goal, holding from the finger gap, slip state, last asked angles) because the policy moved the arm and gripper; attaches the final left and right pictures; logs a `run_skill` event (fields, words, steps, wall and model seconds, the policy's run and step, and `grading_only`, the success flag, for the record only) |
| `hexashell/benches/robocasa/server.py` | `Server.op_run_skill`: puts `$RUA_HARNESS` on the path, calls `policy.hexashell_tool.casa.run_on_casa(self.sim, ...)` and then `casa.settle_controller(self.robot)` so HexaShell's own arm controller holds where the policy left the arm; refusals become `Refused` (the model sees `ValueError`); the reply carries the gripper level |
| `prompts/robocasa/03_api.skill.md` (new) | HexaShell's `03_api.md` plus one row in the motion table and one printed example of `Skill`. HexaShell's own prompt-variant mechanism (`runtime/card.py`: `<part>.<variant>.md` replaces `<part>.md`) uses it only in a run with the policy service |
| `hexashell/benches/robocasa/session.py` | `CasaSession.prompt_variant()` returns `"skill"` when `$RUA_POLICY_SOCKET` is set (in the server's env file or the environment), else `None`. So `03_api.md` is untouched and an agent-alone run gets HexaShell's prompt byte for byte (checked on Bouchet: the default prompt has no "run_skill", the skill variant is 1408 characters longer) |

What runs where. The server-side loop is ours (`policy/hexashell_tool/casa.py`, numpy only): render the
policy's cameras at 256 with robosuite's own render, flip to dataset orientation, build the 16-number
state from the env's observations, ask our policy service (`policy/hexashell_tool/service.py`, our `dem`
env, a Unix socket at `$RUA_POLICY_SOCKET`) for a 16 x 12 chunk, convert the first 8 with
`policy.sim.lerobot_to_env_action`, and play them through `CasaSim.step`. So HexaShell's step count,
horizon and success check are its own, and the episode ends at the first success as for any call.
Messages: `policy/hexashell_tool/wire.py` (JSON plus an npz, no pickle).

**Not changed.** No existing call, controller, success check, split, prompt file or limit. A run without
`$RUA_POLICY_SOCKET` gets HexaShell's own prompt and `robot`; only an undocumented `robot.run_skill` method
exists, and calling it is refused with a message.

**Known limits.** The policy has no learned stop: a skill runs to `max_seconds` (cap 30 s) or the episode's
end. Checkpoints of formats `points_3d`, `points_3d_dist`, `pose_path` and `points_2d` with marks on every
camera are refused (they need the env's depth or a recorded path inside the policy process). A service error
of kind RobotError (task not trained, service down) reaches the model as `ValueError`, since the server can
only refuse.

### 2a. Prompt wording for `instruction` (Nov 28 2026, 17:50)
The first agent-plus-policy episode (OpenDrawer seed 1000, pretrain) called `run_skill('open', object=drawer + pixel)` with no `instruction`, so the bridge sent the generic "Open the drawer." while the task said "the left drawer"; the policy (which reads words only) did not open it. Our measured wording sensitivity (internal notes, Nov 28 16:25) predicts this. The `run_skill` row in `03_api.skill.md` now says the policy reads only `instruction` and to pass `robot.task.instruction` when the skill is the whole task. Episodes before this change are tagged `prompt_v1`.

### 2b. Prompt v3, "skill first" (a labelled design variant, Nov 29 2026)
**Why.** With prompt v2 (2a) on OpenDrawer seeds 1000-1006 (pretrain split, condition (c)) the agent called `run_skill` in only 3 of 7 episodes, always after 140 to 350 steps of driving by hand, and never on seeds 1002 and 1004, which the policy alone solves. Prompt v3 tests whether one sentence that says to try the policy first changes that. It is a separate variant: v2 stays the default and its row is not replaced.

**Patch.** `setup/patches/hexashell_skill_first.patch`, applied on top of `hexashell_run_skill.patch` by `setup/patches/apply_hexashell_bench.sh` (idempotent).

| file | change |
|---|---|
| `prompts/robocasa/03_api.skill_first.md` (new) | `03_api.skill.md` (v2) with one sentence added at the end of the `run_skill` row: "Call `robot.run_skill` first, with the task's own sentence (`robot.task.instruction`); act by hand only if it fails". Nothing else differs |
| `hexashell/benches/robocasa/session.py` | `CasaSession.prompt_variant()` reads `$RUA_PROMPT_VARIANT` (environment or the server's env file): `skill` (v2, the default when unset) or `skill_first` (v3); any other value is an error. Without `$RUA_POLICY_SOCKET` it still returns none (HexaShell's own prompt) |

**Runs.** `policy/slurm/hexashell_bench_agent_plus_policy.sh` with `PROMPT_VARIANT=skill_first TAG=sentence_all18_300k_prompt_v3 CONDITION=agent_plus_policy_pretrain_prompt_v3`. v2 episodes keep `TAG=sentence_all18_300k`.

### 2c. Prompt v4, "skill first, whole task, then by hand" (a labelled design variant, Nov 29 2026)
**Why.** Prompt v3 (2b) scored 7/30 on the 30 pretrain episodes (OpenDrawer 6/10, PickPlace 1/10, Microwave 0/10). Two failure modes: on TurnOnMicrowave the agent gave the press skill caps of 3 to 15 s; on PickPlace it wrote its own sentences and then called `finish` early. v4 keeps v3's rule and adds three clauses against those: pass the task's own sentence for the whole task, keep the default cap on the first call, and act by hand if the skill fails.

**Patch.** `setup/patches/hexashell_skill_v4.patch`, applied on top of `hexashell_skill_first.patch` by `setup/patches/apply_hexashell_bench.sh` (idempotent).

| file | change |
|---|---|
| `prompts/robocasa/03_api.skill_v4.md` (new) | `03_api.skill_first.md` (v3) with its last sentence in the `run_skill` row replaced by: "Call `robot.run_skill` first, for the whole task, with `instruction=robot.task.instruction` (the task's own sentence, word for word, not one you write), and leave `max_seconds` at its default (never below 20 on this first call). If the task is not done after it, act by hand with the steps left; do not finish without trying". Nothing else differs |
| `hexashell/benches/robocasa/session.py` | `CasaSession.prompt_variant()` also accepts `skill_v4` |

**Runs.** `policy/slurm/hexashell_bench_agent_plus_policy.sh` with `PROMPT_VARIANT=skill_v4 TAG=sentence_all18_300k_prompt_v4 CONDITION=agent_plus_policy_pretrain_prompt_v4`.

### 2d. SAM 3 on the CPU for our runs (Nov 29 2026)
**Why.** YCRC cancelled our agent-plus-policy job 35061326 (gpu partition, A40) after about 75 min at 0% GPU use. In that job the GPU only hosts SAM 3 (the segmentation service the agent's vision tools call); the policy already runs on the CPU, and SAM 3 sits idle while the agent waits on the hosted model. So our HexaShell runs move to CPU nodes.

**What differs from William's runs.** William's agent-alone runs (and our earlier (c) runs, prompt v2 and v3, and the first 6 episodes of v4) use SAM 3 on the episode's GPU. Our CPU runs use the same SAM 3 weights (`$SCR/models/sam3/sam3.pt`, bf16 autocast as on the GPU), the same prompts and the same tool code. This changes speed only, not what the agent sees: masks can differ in the last bits (CPU and GPU kernels round differently), not in substance. MuJoCo renders on Mesa's software EGL (llvmpipe) instead of the GPU; the pictures are the same scenes.

**Latency** (`scripts/sam3_latency.py`, 6 kitchen pictures from a v4 record, client-side, including HTTP):

| call | A40 GPU (server log, 1,617 segment and 518 encode calls from our Nov 28-29 jobs) | CPU, Xeon Gold 6526Y, 8 threads (job 35068880) |
|---|---|---|
| encode a new picture | median 0.11 s (p90 0.32 s) | median 1.56 s |
| text prompt on an encoded picture | median 0.05 s (p90 0.15 s, all prompt kinds) | median 0.46 s |
| point prompt on an encoded picture | (in the line above) | median 0.16 s |
| first call on a new picture (encode + text) | about 0.2 s | median 2.0 s |

So each SAM 3 call costs about 0.4 to 1.8 s more on the CPU. An episode's `seconds` (wall clock) in CPU runs therefore includes about (number of SAM 3 calls x 0.4 to 1.8 s) more than the same episode with SAM 3 on a GPU, plus slower software rendering. Compare `seconds` across GPU and CPU runs only with that in mind; success, LLM calls and tokens are not affected by the device. HexaShell's client timeout (30 s per call) is far above these times on Emerald Rapids, Sapphire Rapids and Turin nodes. Not on Cascade Lake (Xeon 8268, no bf16 hardware): encodes took 23 to 50 s there (job 35069559, cancelled; its cut-off episode moved to `invalid_cut_off/`), so the CPU job requests only the newer CPU generations.

**Patch.** `setup/patches/hexashell_sam3_cpu.patch` (services/sam3_server.py only), applied by `setup/patches/apply_hexashell_bench.sh` (idempotent). With `SAM3_DEVICE` unset the server runs on CUDA exactly as before.

| file | change |
|---|---|
| `services/sam3_server.py` | `SAM3_DEVICE=cpu`: build and run the model on the CPU (`DEVICE` instead of `"cuda"`), CPU bf16 autocast, no pinned memory, no CUDA memory stats, `SAM3_THREADS` torch threads (default all; our job uses half the job's CPUs). The installed sam3 package names `"cuda"` in a few places (position-encoding and coordinate caches built with the model, `.cuda()` and `.pin_memory()` calls); in CPU mode a `TorchFunctionMode` (`CudaToCpu`) keeps those on the CPU |

**Runs.** `policy/slurm/hexashell_bench_agent_plus_policy_cpu.sh` (day partition, 16 CPUs, no GPU) runs `hexashell_bench_agent_plus_policy.sh` with `HX_DEVICE=cpu`: SAM 3 on the CPU on a port of its own per job (`HEXASHELL_SAM3_URL`, so several jobs can share a node), no `--egl`, Mesa EGL forced when scavenge places the job on a GPU node.

### 2e. Home the arm before the policy (a labelled design variant, Nov 29 2026)
**Why.** The hand-off test (internal notes, Nov 29 15:00) found that the policy loses 20 to 30 points when it starts with the arm moved 5 to 20 cm off the demo path, and 31 points (48% to 17%, smoke tasks) from the arm poses where HexaShell's agent left it before a `run_skill` call. Every demo starts from the same arm pose (the robot's initial pose: the median frame-0 gripper pose in the base frame is within 0.1 cm and 0.3 deg across the 18 tasks; per-demo spread 1.4 cm and 2.7 deg median). This variant drives the arm back to that pose before the policy's first chunk.

**What changes.** Nothing in HexaShell's code or prompts. Our bridge (`policy/hexashell_tool/casa.py`, `run_on_casa`) reads `$RUA_SKILL_HOME` (in the server's env file); when it is 1, each `run_skill` call first drives the gripper to the task's home pose (`policy/home_poses.json`, from `policy/homing.py compute`) with the env's own arm controller, through `CasaSim.step` (so the steps count in HexaShell's episode and its success check runs on each), base still, gripper opened (`$RUA_SKILL_HOME_GRIP=keep` keeps a closed gripper closed), at most 100 motion steps (`$RUA_SKILL_HOME_STEPS`), stopping within 1 cm and 0.05 rad, then 5 still steps. The policy's step limit is then capped by the steps left. The homing record (steps, start and end error) goes in the `policy` field of the `run_skill` event in events.jsonl, which the model does not see; the `Skill` the model gets is unchanged (its `steps` are the policy's own; `steps_left` includes the homing steps). `$RUA_SKILL_HOME=start` (added Nov 29 evening) homes only on a call at the episode's first step; the policy-alone script uses it, since its scripted cell re-calls run_skill every 30 s and re-homing would reset the arm (and open the gripper) mid-task. With `$RUA_SKILL_HOME` unset or 0 (the default), behaviour is exactly as before: William-matched rows and prompt v2/v3/v4 rows are not affected.

**Runs.** `policy/slurm/hexashell_bench_agent_plus_policy.sh` (or `_cpu.sh`) with `SKILL_HOME=1`, its own TAG and CONDITION, e.g. `PROMPT_VARIANT=skill_first SKILL_HOME=1 TAG=sentence_all18_300k_prompt_v3_home CONDITION=agent_plus_policy_pretrain_prompt_v3_home`.

### 2f. Three-step chains in our copy (research 447, Dec 24 2026)
**Why.** The agent-alone row needs the same chains (cab, sink, fix) as our system rows. HexaShell runs one registered RoboCasa task per episode.

**Where.** Our copy only (`hexashell_ours` on Bouchet), patch `setup/patches/hexashell_chains.patch`. William's folder is untouched. Prompts are unchanged.

| file | change |
|---|---|
| `hexashell/benches/robocasa/protocol.py` | tasks `ChainCab`, `ChainSink`, `ChainFix`; step limits 2986, 3162, 2826 (the chain horizons of our rows); 100 replies, as composite tasks |
| `hexashell/benches/robocasa/sim.py` | for a chain task: build the base task's environment (split target only), then call our `policy/ladder.build_chain` for the start state and `full_system_robocasa.instruction` for the instruction; success = all three step checks hold at once. The three flags go to `$HEXASHELL_CHAIN_LOG` for grading; the model does not get them. Needs `RUA_REPO` |

**Label.** As in the original, the episode ends by itself when the simulator says the task is done. Our system rows end the same way when the whole chain holds.

**Checks.** Fresh scenes equal ours on 15 of 15 seeds (5 per chain, 7000+; layout, style, objects, every joint and body), RoboCasa b4684e6 against 425684d. Start states equal ours on 15 of 15. The three checks agree with ours on 33 of 33 saved states (six solved endings included), and an untouched scene gives no on all three chains (jobs 38439475, 38441637).

**SAM 3.** `hexashell_sam3_cpu.patch` (2d) is applied to this copy too.

### 2g. Guidance pages for the chains, and the settings of the agent-alone rows (research 460, Dec 24 2026)
**Why.** HexaShell's reported RoboCasa365 success is 85.6% with a page of guidance per task and 59.3% without (GPT-6-Astra; its README). A chain has no page of its own, so the row with pages needs the pages of the chain's steps.

**Where.** Our copy only, patch `setup/patches/hexashell_chain_pages.patch`, on top of 2f. The pages themselves are unchanged.

| file | change |
|---|---|
| `hexashell/benches/robocasa/protocol.py` | `CHAIN_PAGES`: the three step tasks of each chain, in alphabetical order (not the chain's order) |
| `hexashell/benches/robocasa/session.py` | with `skills` on, a chain's card gets those three pages under "Notes for parts of this task" and one line: "These pages cover parts of this task. They are in alphabetical order; the step limits in them are those of each part on its own." A missing page stops the episode. Single tasks and runs with `skills` off are unchanged |

**Settings (environment variables, no code change).** Both rows: `max_tokens` 32000 (default 8192), `reasoning_effort` xhigh (default high), `max_turns` 300 (HexaShell: 100 for composite tasks), `history_reasoning` off, `budget_s` 21600 (default 7200). Row P: pages on, picture window 20/14. Row N: pages off, 50/30. Everything else is HexaShell's default.

**Why not the defaults.** In the first wiring check (job 38472847, 8192 tokens per reply) four replies of the cabinet chain were all reasoning, cut at the limit, and the episode ended after 112 of 2986 steps.

**Reply limit and time budget (Dec 25 2026).** Both are now 300 replies and 6 hours, for every agent-alone row and its control, set before any scored scene ran. The first values were 150 replies and 2 hours, then 4 hours. In three practice episodes (seed 7000) all three chains ended at reply 150 with 696, 1,382 and 734 robot steps left, so the reply limit, not the task's step limit, ended them. At their own pace, using every robot step takes 196 to 266 replies. A slow reply takes about 60 seconds, so 300 need up to 5 hours. HexaShell writes both limits into the prompt, so that line changes too: "You have up to 300 replies and 360 minutes for this episode". The robot step limits are unchanged. Each row also reports its successes within 100 and within 150 replies; those come from runs that were told 300, so they are not the same as runs with a lower limit. SAM 3 runs on 4 CPU threads in these rows.

**Learned-policy tool.** `run_skill` is not in this copy: commit 0a2099b has no such call in its code, prompts or RoboCasa pages.

### 2h. The chain's three step sentences on the card (research 460, amendment 6, Dec 25 2026)
**Why.** In the paired rows the LLM picks from a menu of the chain's three skills, listed in a working order, and the drawer's sentence names its side ("Open the left drawer."). The agent alone had only the chain's instruction ("the drawer") and pages in alphabetical order, so it could open another drawer and be scored a failure. No scored scene had run.

**Where.** Our copy only, patch `setup/patches/hexashell_chain_menu.patch`, on top of 2g. It replaces 2g's page order and neutral line. Single tasks (control C) are unchanged.

| file | change |
|---|---|
| `hexashell/benches/robocasa/session.py` | every chain card, with pages or without, gets "Parts of this task:" and one line per step, "- <sentence>". The card does not say that the list is ordered. The line above the pages is now "These pages cover parts of this task; the step limits in them are those of each part on its own." |
| `hexashell/benches/robocasa/protocol.py` | `CHAIN_PAGES`: same pages, now in the order of `policy/ladder.py` `CHAINS` |
| `hexashell/benches/robocasa/sim.py` | passes the sentences of `ladder.build_chain` to the card (the source of the paired rows' menu); logs cabinets and drawers (next row) |
| `hexashell/benches/robocasa/chain_doors.py` | new, grading only: how far every cabinet door and drawer within 2 m of the start was opened, written next to the chain log. The class is copied unchanged from the policy-alone rows. The model never gets it, and an error in it does not end the episode |
