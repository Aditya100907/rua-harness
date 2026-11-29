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
