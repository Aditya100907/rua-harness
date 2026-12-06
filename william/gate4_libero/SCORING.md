# How a done-check is scored against these frames

1. Unit: one (episode, expected step) pair, 120 in all: 60 episodes (LIBERO-10 tasks 0, 2, 3; scenes 0-19 each) x 2 steps.
2. Input the method may use: only the files in `frames/` for that episode (front and wrist at 512 px, color and depth in mm), plus the step's statement in `steps.csv`. Nothing else from the simulator.
3. Output: one answer per pair, done (1) or not done (0). No answer counts as wrong.
4. Ground truth: `sim_answer` in `steps.csv` (the simulator's predicate for that step at the episode's end). It is for grading only.
5. Main number: agreement with `sim_answer` over the 120 pairs, with a Wilson 95% interval.
6. Also report the two error kinds separately: says done when not done (false done, the costly one: the agent stops early) and says not done when done (false retry).
7. Report per statement (6 rows), since one statement can dominate: in this set sim_answer is 1 for 105 of 120 pairs.
8. Report cost: model calls, tokens and seconds per pair.
9. Baseline to beat (Qwen3.8-Flash-Next, one yes/no question per pair): 43/120 on the 128 px frames the agent sees, 58/120 on 512 px renders of the same states. Known problems: the drawer statements cannot be seen from these views, and the tomato-sauce question named a "bottle" (the sauce is a can; a ketchup bottle stands on the table).
10. Score a new method on these exact 120 pairs first; a fresh rollout set changes the episodes and the answer balance.
