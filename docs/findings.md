# Findings: current best understanding

Each claim, evidence for, evidence against, confidence. Revised as results arrive. Last revised Nov 27, 00:20.

| # | Claim | For | Against | Confidence |
|---|---|---|---|---|
| 1 | Our data pipeline and simulator conventions match the demos | replay 30/30, wiring 30/30, state at reset equal to 1e-8, image within 2 grey levels | none | high |
| 2 | Stock DEM, trained here, reproduces the paper's level (55.6% on 18 tasks) | with regression instead of MeanFlow: 51.2% on 18 tasks at 300k (921/1800) | run1 20k: 0% on drawer and pick-place; open-loop error worse than the mean action; output dominated by sampling noise, images barely used (journal Nov 27 06:45) | medium-high with regression (one seed); MeanFlow as trained here does not learn |
| 3 | Points help the policy more than names alone | GR00T 2 (2D points 55.6% to 83.3%); X-Harness (sub-goal + 2D point 51.9% vs 34.0%); ours: points drawn on the images beat the sentence on drawer and microwave over 3 seeds (65 vs 53%, 56 vs 44%) | ours: no gain on pick-place; learned 3D point tokens are worse (1 seed); success is flat up to 10 cm of point error; the policy does not follow a point to a distractor (gripper near the distractor in 1 to 5 of 50) and collapses when the object name is removed, so it relies on the text | medium for 'drawn points raise success'; low for 'points steer the policy' |
| 4 | An agent with general tools already does well on RoboCasa | HexaShell: 59.3% without skills, 85.6% with skills on RoboCasa365 (their README; not run by us) | different split and seeds from ours | medium |
| 5 | Hindsight grasp points are a fair stand-in for an agent's points | labels within the object's extent on 120/120 checked pick demos | test-time "perfect" points are body origins, 2 to 6 cm median from the label points | medium |

## Dec 13 decision number (from the research synthesis; tracked from Nov 28)
**Definition:** the perfect-command success gap between the best and worst of F2 (kv_text), F3 (points_2d) and F4 (3D points + point map) at ambiguity level L3 (identical-twin scenes), counted only if every format loses at least 15 points without its command (no-command control). Gap of 10+ points: continue to Jan 22. Below: move the work to NeurIPS (Adi decides).
| Date | Gap at L3 | No-command drops | Status |
|---|---|---|---|
| Nov 28 | not measurable yet: no L3 (twin) scenes or twin-trained checkpoints; at L0 the F2/F3/F4 spread on 3 tasks is points_2d 65 / kv_text 55 / points_3d 41 on the drawer (old labels, points_3d one seed) | no-command control running (first results due today) | twin data being built; relabelled runs next |

| 6 | Under a real agent, a coordinate format loses its perfect-command lead | pilot (Qwen3-VL-8B, 10 episodes per task, old labels): points_2d 17/30 perfect vs 6/30 agent; sentence 10/30 vs 5/30; agent pointing error 10 to 16 cm, at or beyond the policy's capture radius | one seed, small n, old labels | low (pilot) |

## Track B results and what each changes in the Track A system (one line each; newest last)
- Regression head instead of MeanFlow (gate): the system's policy is a DEM backbone with a regression head; it trains in hours and reaches 51.2% over 18 tasks, so Track A can use it now.
- Drawn points beat the plain sentence on drawer and microwave with perfect commands (65 vs 53%, 56 vs 44%, 3 seeds, old labels): if the agent can point well, the system should send drawn points, not only a sentence.
- The policy follows the name, not the point (distractor test): in ordinary scenes the agent's object name decides what gets grasped, so naming errors, not pointing errors, are the main risk to system success today.
- Tolerance is flat to about 10 cm and falls by 20 to 40 cm on some checkpoints: the agent's pointing must stay within roughly 10 cm; beyond that the system should snap the point to an object or fall back to text.
- Open-model commander pilot (Qwen3-VL-8B, 10 cm to 16 cm pointing error): with an open agent writing commands, points lose their lead (6/30 vs 5/30), so the system's default command should stay sentence-first until pointing is fixed (snap control running).
- Label/test mismatch (microwave points 20 cm off): the system must define the command point the same way in training and at run time; run_skill and the commander use the test-time definition.

- (Track B, Nov 28 15:40) With an exact snapped point the drawer still fails 10/10 because the agent says "drawer handle" where training said "drawer": the system needs a fixed vocabulary between agent and policy (an enum of names in the tool schema, or text augmentation in training), or the point must be followed over the name.

- (Track B, Nov 28 15:45, P-1) Drawer failures are reach-and-pull failures, not wrong-drawer choices (0 to 3 wrong in 100, both formats): in the system, a drawn point helps the policy execute (where to grasp) more than it helps pick the object, so the agent's point quality matters even when its words already identify the target.

- (Track B, Nov 28 16:25) Perfect point, agent's name: drawer success falls from 37/50 to 17 ("drawer handle"), 21 ("right drawer") and 0 ("left drawer handle"). In the system, run_skill must map the agent's words onto the policy's training vocabulary (or the policy must be trained on paraphrases) before any pointing gain shows.

- (Track A, Nov 28 16:30) run_skill inside HexaShell's port reproduces our eval bit for bit (OpenDrawer seeds 1000-1009, 9/10 both, same steps), 52.8 s wall per episode vs 113.7 s in our eval. Rollouts are chaotic (tiny numeric differences flip outcomes), so all three conditions must share device and precision, and episode counts must be large enough that per-seed flips average out (50 per task, not 10).

## Frontier gate (all three must hold before asking Adi for frontier-model API use)
| Condition | Threshold | Current | Evidence |
|---|---|---|---|
| 1. Point followed in name-point conflicts (**twin case is the gate**; cross-class reported separately) | >= 50% | twin: pending (tw_points_2d); text-only baseline goes to the twin 1 of 20 (position prior). Cross-class: 2 to 10% (distractor test, old labels) | sweeps distractor; twin conflict test pending |
| 2. Unseen-object success with perfect points, relative to seen | >= 0.5 | blocked on the split fix (old objsplit results are rough: the held-out objects appear in other tasks' training scenes) | evalheldout CSVs |
| 3. Composite tasks: agent plus policy beats policy alone | yes | pending (composite chaining test running) | composite CSVs |
