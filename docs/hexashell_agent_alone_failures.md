# HexaShell agent alone: why the episodes fail

Written Sun Nov 29 2026, about 20:30 ET. Condition (a) of the system benchmark (`docs/system_benchmark.md`): William's
HexaShell agent with its own robot calls, no policy. Read from his records on Bouchet (read-only), copied to
`results/parts/william_baseline/` (git-ignored; frames, pictures and workspaces left out). Analysis script:
`scripts/hexashell_agent_alone_analysis.py results/parts/william_baseline out.json` (reads `result.json`,
`events.jsonl`, `states.jsonl` and `cells.jsonl` per episode).

## Setup (from his `result.json` files)

- HexaShell 0a2099b (pretrain run clean; target run `0a2099b-dirty`), RoboCasa vendored b4684e6.
- Model Qwen3.8-Flash-Next on Yale's ycrc-llm endpoint, reasoning effort high, 8192 max tokens per reply,
  40 replies per episode (`max_turns`), 2 h wall budget, 3 nudges after a reply with no tool call,
  `skills: false`, SAM 3 on the episode's A40, no depth input to the model.
- Step limit = the task horizon at 20 Hz: OpenDrawer 750, PickPlaceCounterToCabinet 750, TurnOnMicrowave 450.
- Seeds 1000 to 1009 per task.
- Two runs:
  - **pretrain** (`results/baseline`, CSV `results/2026-11-27_agent_only_pretrain_n10.csv`): 30 rows. The 10
    TurnOnMicrowave rows are invalid: the endpoint answered 502 "upstream unavailable" (end `gateway_error`, 9 at
    step 0 with 0 replies, seed 1000 after 6 replies). He is rerunning them. 20 valid episodes.
  - **target** (`results/target_baseline`, job 35105082, running at 20:00; job 35096769 was cancelled at 17:31
    after its first episode and left an unfinished OpenDrawer 1000 folder). 6 finished episodes so far,
    OpenDrawer 1000 to 1005.
- Two OpenDrawer folders without `result.json` (seeds 1007 and 1009, cut off by cancelled jobs) are not in the
  CSV and are left out. One earlier test episode (`open_drawer_pretrain/OpenDrawer_s1000`) is left out too.

## Results

| run | task | success | ends: reply limit / step limit / gave up (`finish`) / no tool call | mean steps used | mean replies | mean wall s |
|---|---|---|---|---|---|---|
| pretrain | OpenDrawer | 0/10 [0, 28] | 8 / 1 / 1 / 0 | 525 of 750 | 37.9 | 936 |
| pretrain | PickPlaceCounterToCabinet | 0/10 [0, 28] | 8 / 0 / 2 / 0 | 448 of 750 | 38.9 | 592 |
| pretrain | TurnOnMicrowave | invalid (endpoint 502), rerun pending | | | | |
| target | OpenDrawer (1000-1005) | 0/6 [0, 39] | 4 / 0 / 0 / 2 | 457 of 750 | 37.3 | 1415 |

Brackets: 95% Wilson intervals. Wall time is 82 to 98% model time (median 94% pretrain, 97% target); median
seconds per model request 12.7 (pretrain) and 27.5 (target, the endpoint was busier).

**The reply limit ends most episodes, not the step limit.** 20 of 26 valid episodes stop at 40 replies (or
two at a no-tool-call stop) with steps left: OpenDrawer pretrain 101 to 592 steps left, PickPlace 57 to 562,
target 131 to 374. Only 1 of 26 used all its steps (OpenDrawer 1006). The 3 `finish` calls are the model
giving up with `no_budget` when it judged the remaining steps too few (2, 113 and 45 steps left).

## What the model does

Every episode opens the same way: `robot.task`, `robot.state()`, then SAM 3 `find` on a camera and `measure`
(3-D size and center of the mask), then `look` (pictures). After that it alternates between perception and
reachability checks, and makes few real moves (counts from `events.jsonl`; HexaShell's own `robot_calls`
counts dry runs and refused moves as `goto` too):

| per episode, mean | OpenDrawer pretrain | PickPlace pretrain | OpenDrawer target |
|---|---|---|---|
| `goto` executed | 5.8 | 7.1 | 2.8 |
| `goto` dry runs (reachability check, no motion) | 33.6 | 63.0 | 60.3 |
| of all `goto` calls, reported unreachable | 15.2 | 31.6 | 38.7 |
| executed moves BLOCKED (arm against a fixture or joint limit) | 2.5 | 1.5 | 1.3 |
| `drive` (base) | 8.5 | 6.4 | 12.8 |
| `to_world` (pixel to 3-D point) | 140 | 1197 | 12 |
| SAM 3 requests | 33 | 52 | 56 |
| replies cut at the 8192-token cap (episodes with one) | 1.2 (7/10) | 0.1 (1/10) | 1.3 (2/6) |
| Python errors in a cell (episodes with one) | 2.3 (8/10) | 2.2 (8/10) | 1.0 (5/6) |

Typical sequence, OpenDrawer pretrain seed 1004, one letter per robot call, one group per reply (T task,
S state, F find, M measure, L look, W to_world, G goto incl. dry runs, D drive, H home, g gripper):
`TS F L F - - MFM FF M GG WWWWW G HD L L WWWWWW D L FF GGG G DGG DGG DGGGGG ...` then three replies that each
scan 60 to 400 pixels with `to_world` to fit a plane to the drawer front, then `DGGGGGG GD Gg D DGGGGG G`, at
reply 40. PickPlace scans are larger: single replies call `to_world` on more than 1,000 pixels.

Patterns:
- **Dry-run search.** The model tests grids of pitch, yaw and position with `goto(..., dry_run=True)` (no steps
  used) and gets "unreachable" on many of all its `goto` calls (OpenDrawer 39%, PickPlace 45%, target 61%). This is cheap in steps
  and expensive in replies.
- **Base repositioning.** OpenDrawer handles are low (z about 0.75 to 0.79 in the start frame) and under the
  counter edge; the model drives the base 5 to 21 times, and 1 to 4 drives per episode are blocked by fixtures.
- **Small code errors** cost replies: `Mask#5` typed as a Python name (SyntaxError) in 3 episodes, imports the
  sandbox refuses (`traceback`, `inspect`, `types`, `robot`), wrong attribute names (`Spot.x`, `Mask.mask`).
- **Probing for scene truth.** In PickPlace seed 1009 the model tried `robot._call(name)` for `list_objects`,
  `get_scene_info`, `dump_scene` and four more names. All returned "robot has no '...'" : the sandbox held, the
  agent got no simulator ground truth.

## Where the arm ends up

No ground-truth handle or object position is logged in his records (grading-only facts are not in them), so
distances are to the model's own measured target: the SAM 3 `measure` center closest to its executed `goto`
targets (its perceived handle or object). The arm position is the logged grasp point in the same start frame
(checked: the last state equals the last reached `goto` target). These distances measure execution, not
whether the model picked the right drawer.

| | OpenDrawer pretrain (10) | PickPlace pretrain (8 with a measured target and a move) | OpenDrawer target (5) |
|---|---|---|---|
| closest approach to the target, cm (sorted) | 1.9, 2.0, 2.3, 13.8, 16.1, 16.1, 16.3, 16.9, 21.7, 21.8 | 0.0, 0.1, 0.3, 0.5, 3.3, 4.7, 5.3, 12.6 | 13.7, 29.0, 33.4, 34.9, 51.7 |
| median closest, cm | 16.1 | 1.9 | 33.4 |
| at the end, cm (median) | 24.7 | 35.4 | 65.5 |
| gripper closed in (episodes) | 4 | 8 | 1 |
| closed on something | 0 of 4 (all closed to 3 to 4 mm: empty) | 7 held the object (HexaShell's carry check), 1 closed on 3.9 cm not logged as held | 0 of 1 (3 mm: empty) |

- **OpenDrawer: the handle is never grasped.** 0 of 16 episodes ever had the handle in the gripper. In 3 of 10
  pretrain episodes the grasp point came within 2 to 2.3 cm of the handle and closed empty beside it; in the
  other 7 the arm never got closer than 14 to 22 cm, because the poses that reach a low handle under the counter
  edge hit joint limits or are BLOCKED. In the target kitchens it gets less close (median 33 cm), with more base
  driving and more unreachable dry runs.
- **PickPlace: grasping works, placing does not.** The arm reaches the object (median 1.9 cm) and holds it in
  7 of 10 episodes, then fails on the way to the cabinet: the shelf is at z about 1.4 to 1.5, at the edge of the
  arm's reach from where the base can stand, and the object slips during the carry (1001, 1002) or the model
  runs out of replies while dry-running placement poses. In 2 episodes (1007, 1008) the arm never moved to the
  object; the model spent its replies on base drives (10 and 22, 7 and 4 blocked) and scans.

## Quotes from the records

- OpenDrawer pretrain 1000, last reply: "The step budget is exhausted (2 steps left) and the drawer was never
  successfully grasped: the gripper kept closing empty beside the handle, and the arm was at joint limits
  reaching the low drawer from this base position." (dash replaced by a colon)
- PickPlace pretrain 1002, `finish` call: "The pear was successfully located and grasped three times from the
  marble counter, but it repeatedly slipped out of the gripper during the lift/carry toward the open wall
  cabinet shelf (the reachable poses on the shelf at z~1.44 were at the very edge of the arm's workspace ...)."
- PickPlace pretrain 1008, reasoning in its 40th reply: "Maybe use pitch ~45-60 (hand angled) to reach further
  up-forward. Let's test a grid of pitch/yaw values ... Let me run a dry-run grid."

## What it means for the system

- The agent alone fails for a reason the policy addresses directly: low-level contact (grasping a low handle,
  carrying to a high shelf) costs it its reply budget. Policy alone on the same pretrain seeds: OpenDrawer
  4/10, PickPlace 3/10; on target seeds 1000-1009 (our evaluation, same kitchens by layout and instruction):
  8/10 and 4/10.
- The 40-reply limit, not the 750-step horizon, is the binding budget for the agent. That is a fair limit
  (HexaShell's default, the same in (c)), but it means an agent-plus-policy design wins by spending few replies
  per physical job; prompt v3's step-0 handover does exactly that (20.7 replies against 38.4).
- Token cost of failing: 782k input and 89k output tokens per pretrain episode (OpenDrawer and PickPlace),
  751k and 99k on target. Free here (Yale-hosted), but it is the column the paper reports.

Not done: TurnOnMicrowave (pending his rerun); target PickPlace and Microwave (his job is on OpenDrawer 1006
at 20:00); frames and pictures not looked at; no check that the model's measured target was the correct drawer
(needs simulator truth, which his records do not carry).
