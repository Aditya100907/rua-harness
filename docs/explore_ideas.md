# Explore ideas: cheaper and faster hand-offs without the LLM (Nov 29)

Helper started Sun Nov 29, 12:00, under Adi's "explore aggressively" order (STANDING_ORDERS item 6: any other
idea). Three ideas that no other helper covers, all run in parallel, none needs new policy training.

## Why: where the time goes today

Policy alone, 20k checkpoints, 3 smoke tasks, 100 episodes per task (Nov 27 CSVs, seeds 1000-1099):

| checkpoint | share of robot steps spent in failed episodes | median steps, success / failure | model share of wall time (CPU) |
|---|---|---|---|
| fs_mse_sentence 20k | 82% | 150 to 230 / horizon (450 or 750) | 24% |
| fs_mse_points_2d 20k | 74% | 145 to 233 / horizon | 17% |

A failed skill call runs to the horizon, three times longer than a success. Inside the agent loop that time is
also the agent's: it cannot act until run_skill returns (litreview file 61 section 0: "a failed 30 s call
leaves 150, 150 and 0 steps for the agent to recover"). So the biggest cheap win is a signal that tells the
system, without the simulator and without an LLM call, that the skill is done or has failed.

The bar any learned signal must beat is a plain time cap. Simulated on the same CSVs (cap chosen on test seeds
here, so optimistic; in use it must come from demo lengths):

| cap | sentence: successes lost, robot steps kept | points_2d: successes lost, robot steps kept |
|---|---|---|
| 300 | drawer 7/46, 52%; pick-place 4/26, 45%; microwave 3/43, 74% | 7/69, 62%; 7/28, 46%; 2/60, 78% |
| 400 | 3/46, 63%; 1/26, 58%; 2/43, 91% | 4/69, 71%; 2/28, 59%; 0/60, 93% |
| 500 | 2/46, 74%; 1/26, 70% | 3/69, 80%; 0/28, 71% |

So a 400-step cap already saves about 40% of robot time on drawer and pick-place for 2 to 6% of successes.

(Sections for ideas 1 to 3 below are filled in as results arrive.)

## Idea 2: execute the whole action chunk (speed)

**Rationale.** The policy predicts 16 actions and we execute 8 before asking again. Executing all 16 halves the
policy calls. DEM's own ablation (litreview file 08, DEM section) found 16/8 (55.6%) and 8/4 (55.9%) chunking
equal and replanning every step worse (50.6%); the tiny-policy LIBERO study in the same file found the opposite
(replanning every step best). We had never measured it on our checkpoints.

**Setup.** Test-time only, no retraining: `policy.eval --execute {4, 8, 12, 16}`, fs_mse_sentence and
fs_mse_points_2d at 20k (seed 0), 3 smoke tasks, 50 episodes per task (seeds 1000-1049), CPU nodes (day and
scavenge arrays 35069357-64). Results: results/2026-11-29_policy_only_exh{4,8,12,16}_*.csv.

**Result.** (150 episodes per cell, 95% Wilson intervals; ms per robot step on CPU nodes, which vary by node type)

| checkpoint | execute | success | model ms / step | wall ms / step | paired vs execute 8 (only 8 / only other) |
|---|---|---|---|---|---|
| sentence | 4 | 57/150, 38.0% [31, 46] | 97 | 329 | 14 / 9 |
| sentence | 8 | 62/150, 41.3% [34, 49] | 63 | 293 | |
| sentence | 12 | 58/150, 38.7% [31, 47] | 43 | 239 | 13 / 9 |
| sentence | 16 | 60/150, 40.0% [33, 48] | 22 | 241 | 13 / 11 |
| points_2d | 4 | 68/150, 45.3% [38, 53] | 145 | 344 | 26 / 8 (sign test p = 0.003) |
| points_2d | 8 | 86/150, 57.3% [49, 65] | 54 | 256 | |
| points_2d | 12 | 78/150, 52.0% [44, 60] | 40 | 250 | 15 / 7 (p = 0.13) |
| points_2d | 16 | 83/150, 55.3% [47, 63] | 22 | 246 | 17 / 14 (p = 0.72) |

- Executing the full 16-step chunk costs no measurable success (sentence 60 vs 62, points_2d 83 vs 86 of 150,
  paired flips balanced) and cuts policy compute per robot step by about 2.5 to 3x. Wall time per step on CPU
  falls only about 5 to 18%, because simulation and rendering dominate (model share of wall time 17 to 24% at
  execute 8).
- Replanning more often hurts: execute 4 loses 18 episodes on points_2d (26 lost, 8 gained, p = 0.003) and 5 on
  sentence. This agrees with DEM's own ablation and goes against "closed loop is always safer".
- For the system: on the real arm or a GPU-less laptop, where the policy forward pass is the cost, use
  execute 16 (half the forward passes for free). In simulation the saving is small. Do not lower execute below
  8 as a robustness fix.
- One training seed per checkpoint, 3 tasks. Not yet run: execute 16 on the 18-task checkpoints.
