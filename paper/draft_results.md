# Results (first draft, for Adi to review)

Sun Nov 29 2026, from `docs/findings.md`, `docs/research_journal.md`, `docs/system_benchmark.md`, `docs/vlm_commander.md` and `results/`. Nothing here is a claim yet; the final claim is Adi's (see "Open for Adi").

**Conventions.** Success is "k/n, rate [Wilson 95% interval]". A *training seed* is one policy trained from scratch; where three exist they are the unit and per-seed values follow in brackets. "One seed" marks a single trained policy. *Perfect commands* come from simulator ground truth. *Smoke tasks*: OpenDrawer, PickPlaceCounterToCabinet, TurnOnMicrowave. The *policy* is DEM with a regression head. **[not trusted]** rows are kept for the record only.

---

## 1. The system (Track A)

### 1.1 Agent alone, policy alone, agent plus policy

William's setup: HexaShell 0a2099b, RoboCasa *pretrain* split (kitchens outside our policy's training layouts), seeds 1000 to 1009, agent Qwen3.8-Flash-Next (Yale-hosted, free, reasoning high, 40 replies). Policy: our 18-task sentence checkpoint at 300k behind `run_skill`, on CPU in float64. *Prompt v2* adds `run_skill` to HexaShell's API table. *Prompt v3* adds one sentence: "call `run_skill` first with the task's own sentence; act by hand only if it fails".

| Condition | OpenDrawer | PickPlace | Microwave | All 3 | Wall s / ep | LLM calls / ep | Prompt / completion tokens / ep |
|---|---|---|---|---|---|---|---|
| (a) Agent alone (William) | 0/10 [0, 28] | 0/10 [0, 28] | pending (endpoint 502, rerun) | 0/20, 0% [0, 16] (2 tasks) | 764 | 38.4 | 782k / 89k |
| (b) Policy alone | 4/10 | 3/10 | 0/10 | 7/30, 23% [12, 41] | 57 | 0 | 0 |
| (c) Agent + policy, prompt v2 | 0/10 | 0/10 | 3/10 | 3/30, 10% [3, 26] | 509 | 33.3 | 633k / 67k |
| (c) Agent + policy, prompt v3 | 6/10 | 1/10 | 0/10 | 7/30, 23% [12, 41] | 229 | 20.7 | 348k / 30k |

One policy seed, one LLM run per episode, 10 episodes per cell. On William's 7 OpenDrawer seeds: (a) 0/7, (b) 2/7, (c) v2 0/7.

- **Agent alone fails on contact, and on its reply budget:** 16 of 20 episodes end at the 40-reply limit with 57 to 592 steps left. It never grasps a drawer handle (closes empty within 2 cm in 3 of 10, otherwise blocked by joint limits 14 to 22 cm away); on PickPlace it holds the object in 7 of 10 but never reaches the high cabinet shelf with it. Most replies go to reachability dry runs and pixel-to-3-D scans (`docs/hexashell_agent_alone_failures.md`).

- **Under v2 the agent rarely hands over:** `run_skill` in 7 of 30 episodes, late (median step 287 of 750), from a moved base. It tries the job by hand first and runs out of replies or steps.
- **v3 changes behaviour, not success:** `run_skill` in 24 of 30, at step 0 in 20; tokens and time halve; total equals policy alone. v3 loses Microwave (0/10 vs v2's 3/10, which came from the agent pressing by hand where the policy scores 0/10). On PickPlace the agent rewrote the sentence and capped the skill at 20 to 30 s.
- **Cost:** policy alone about 1 minute per episode; agent plus policy 4 (v3) to 8.5 (v2) minutes, 84 to 97% of it model time (7 v2 episodes).
- **Running:** prompt v4 (skill first on the whole task, default cap, then by hand). It was designed on these 30 seeds, so a gain needs fresh seeds.
- **Split:** on the target split it trained on, the same checkpoint scores 73, 41 and 51 of 100 on these tasks.

**Target split (the kitchens the policy trained on), same seeds, model and limits; homing on. Partial (Nov 29 evening).**

| Condition | OpenDrawer | PickPlace | Microwave | All 3 | Wall s / ep | LLM calls / ep | Prompt / completion tokens / ep |
|---|---|---|---|---|---|---|---|
| (a) Agent alone (William) | 0/7 so far [0, 35] | pending | pending | pending | 1349 (7 eps) | 37.7 | 756k / 100k |
| (b) Policy alone (via HexaShell) | 9/10 | 4/10 | 5/10 | 18/30, 60% [42, 75] | 62 (CPU) | 0 | 0 |
| (c) Agent + policy, prompt v2 + home | running | running | running | pending | | | |
| (c) Agent + policy, prompt v3 + home (design variant) | running | running | running | pending | | | |

Policy alone through HexaShell matches our own evaluation on these seeds (16/30, same outcome on 26 of 30). Our seconds are CPU-node seconds; William's are A40 seconds. Details: `docs/system_benchmark.md`, "Target split, three-way".

### 1.2 The 18-task policy rows and baselines

Target split, seeds 1000+, 50 episodes per task (100 for sentence 300k). One seed each.

| Policy | Step | Tasks | Success |
|---|---|---|---|
| DEM regression, sentence | 300k | 18 | 921/1800, 51.2% [48.9, 53.5] (DEM paper, MeanFlow: 55.6%) |
| DEM regression, sentence | 250k | 18 | 448/900, 49.8% [47, 53] |
| DEM regression, 2D points | 250k | 18 | 422/900, 46.9% [44, 50] |
| DEM regression, structured text | 250k | 18 | 321/900, 35.7% [33, 39] |
| Diffusion Policy (DP), same demos | 100k | 17 | 83/850, 9.8% [8, 12] |
| Xiatao's MeanFlow head (hkd), his 8 tasks, execute 5 | shipped | 8 | 251/400, 62.8% [57.9, 67.3] (his: 62.5%) |
| Ours (sentence 300k) on the same 8 tasks | 300k | 8 | 523/800, 65.4% [62.0, 68.6] |
| Xiatao's hkd on all 18 | shipped | 18 | 231/900, 25.7% [22.9, 28.6] (0 on the 10 tasks it never trained on) |

DP on the 3 smoke tasks at a matched 20k budget, 3 seeds: 74/900, 8.2% [7, 10] (seeds 8.3, 8.0, 8.3%) against 39.8% for DEM sentence (seeds 38.3, 34.3, 46.7). DP learns slowly; the paper must state the budget. Our conversion reproduces Xiatao's number (zero test 0/60), so our MeanFlow failures are in training.

### 1.3 Composite tasks

Four composite tasks whose steps all map onto the 18 trained skills (StackBowlsCabinet, KettleBoiling, WashLettuce, DeliverStraw), the same 20 demo scenes per condition, the 18-task sentence policy.

| Condition | Success | Where chains break |
|---|---|---|
| Policy alone, demo subtask sentences, 1.5x demo time | 0/80 [0, 5] | first pick-and-carry; lettuce lifted 1/20, kettle 0/20 |
| Policy alone, composite horizon | 0/80 [0, 5] | same |
| Agent (Qwen3-VL-8B) + policy | 0/80 [0, 5] | same; agent says "done" early in 59/80 |
| PrepareCoffee, policy alone | 0/100 (demo budget), 0/20 (horizon) | the cabinet mug pick (not a trained skill), 20/20 |

The agent gets further on non-grasp stages: faucet on in 13/20 WashLettuce scenes, 65% [43, 82], against 0 and 1/20 for the policy alone, and the smaller bowl into the cabinet in 4/20 against 0/20. One run each; progress checks pass the replay test. The agent used 5 to 7.4 LLM calls and 11k to 19k input tokens per episode. Not run: Flash-Next on composites, agent alone on composites.

---

## 2. The interaction layer (Track B)

### 2.1 Format study (perfect commands)

3 smoke tasks, 20k steps, 100 episodes per seed per task.

| Format | Seeds | Drawer | Pick-place | Microwave |
|---|---|---|---|---|
| Sentence | 3 | 53% [48, 59] (47, 67, 46) | 22% [17, 27] (11, 28, 26) | 44% [39, 50] (45, 45, 43) |
| Structured text (kv_text) | 3 | 55% [49, 60] (52, 51, 61) | 23% [19, 28] (24, 31, 15) | 48% [42, 53] (56, 41, 46) |
| 2D points drawn on the image | 3 | 65% [59, 70] (64, 69, 62) | 23% [19, 28] (22, 28, 20) | 56% [51, 62] (65, 60, 44) **[label mismatch]** |
| 3D points + point map | 2 | 50% [43, 57] | 6% [3, 10] | 12% [8, 17] **[label mismatch]** |
| 3D points + color | 1 | 33% [25, 43] | 7% [3, 14] | 25% [18, 34] **[label mismatch]** |
| Pose path (demo's own path) | 1 | 56% [46, 65] | 16% [10, 24] | 38% [29, 48] |

n = 300 per cell for 3 seeds, 200 for 2, 100 for 1.
- 2D points lead the sentence on the drawer (seed means 65 vs 53; intervals just touch), not on pick-place. Structured text equals the sentence.
- **[label mismatch]** The old microwave training points sit about 20 cm (median) from the button the policy is pointed at in test. Those scores do not count.
- **The drawer gain is execution, not choice:** wrong-drawer openings are 0 to 3 in 100 for both formats.
- **Without a command** every format falls by 15 points or more (the Dec 13 condition): sentence 189/450 to 8/450, 2D points 221/450 to 81/450 (3 seeds), 3D points 29/150 to 6/150 (one seed).
- **On 18 tasks the order flips** (1.2): sentence 49.8, points 46.9, structured text 35.7 at 250k, one seed each.
- **[not trusted] fsc_points_2d (test-time labels):** 134/450 vs 207/450 for old labels at 15k. Training seeds 0 and 1 ignore the dot (open-loop error unchanged without it); seed 2 fits normally. A fit failure of the small left-only mark, not a label effect. All s0/s1 numbers are set aside. The P-2 drawing (large mark, every camera) fits normally in 6 of 6 runs (p2 in 2.5).
- **[not trusted until rescored] depth-noise point-map runs:** they scored 0 to 1/300 because evaluation used clean depth while training used D435 noise. Fixed in commit 7278943. At matched noise the drawer returns to 34/50 and 36/50 (one seed each); the clean-trained run scores 0/150 at every noise level.

### 2.2 Tolerance

Point-error sweep, 2D points, training seed 0, drawer: 37, 37, 37, 36, 36 of 50 at 0, 1, 2, 5 and 10 cm; 28/50 at 20 cm and 13/50 at 40 cm. Over the 3 tasks, 10 cm costs 11 of 150 (73 vs 84). Other seeds and formats are as flat. A flat curve can also mean the point is barely used.

### 2.3 Name versus point

In ordinary scenes the policy follows the object name, not the point. With the grasp point on a cross-class distractor, the gripper reaches the distractor in 1 to 5 of 50 per seed. Dropping the name collapses the drawer (37 to 2 and 36 to 0 of 50, seeds 0 and 2). With an exact point, changing only the agent's word cuts the drawer from 37/50 to 17 ("drawer handle"), 21 ("right drawer") and 0 ("left drawer handle"). Yet the dot is linearly readable from every checkpoint's vision tokens (R^2 0.77 to 0.97), and moving it to an identical twin bends the points policy's first action chunk toward it in 86 to 93% of held-out frames (sentence: 57 to 67%). The dot is seen and used; when name and dot disagree, the name wins. The fix is training signal.

### 2.4 Twins, swapped twins, name dropout, unseen objects

**Twins** (PickPlaceCounterToCabinet with an identical copy of the target on the counter; 50 held-out twin scenes, 3 training seeds, 20k):

| Test | 2D points (twin-trained) | Sentence (twin-trained) |
|---|---|---|
| Point on target, success | 50/150, 33% [26, 41] (26, 12, 12 of 50) | 21/150, 14% [9, 20]; with a spatial word 29/150, 19% [14, 26] |
| Point on the off-path twin: went to pointed copy, of episodes reaching a copy | 45/52, 87% [75, 93] (91, 79, 88%) | 6/65, 9% [4, 19] |
| Same, of all episodes | 45/150, 30% [23, 38] | |
| Swap: twin on the demo path, point on the moved target, of episodes reaching a copy | 51/56, 91% [81, 96] | target 10/300, 3% [2, 6]; twin 112/300, 37% [32, 43] (6 checkpoints) |
| Swap, success | 12/150, 8% [5, 13] | 4/300 |

The point decides which copy, on and off the demo path. Sentence policies go where demos went; a spatial word does not help. Half of all episodes reach neither copy: reaching, not choosing, is the bottleneck. Twin training also transfers to cross-class conflicts: 31/100, 31% [23, 41], go to a different-class distractor (2 seeds), against 0 to 10 of 50 before.

**Name dropout** (30% of training commands without the name), old labels, one seed: the policy no longer needs the name (perfect 75/150, name dropped 77/150) and does need the point (point dropped 46/150). It still does not follow a cross-class point (0/50). The 3D-point-plus-color variant ignores its point (87 vs 89/150).

**Unseen objects (split v2 only).** Split v2 holds out 12 object categories from every task's scenes, decor and near-twins included. Its locked test half is untouched. Results are on PickPlaceCounterToCabinet's 35-scene validation half:

| Policy | Seeds | Seen | Held out | Ratio |
|---|---|---|---|---|
| 2D points, 30% name dropout | 3 | 83/300, 27.7% [23, 33] | 28/105, 26.7% [19, 36] | 0.96 (1.00, 1.18, 0.69) |
| 2D points, no dropout | 1 | 29/100 | 4/35, 11.4% [5, 26] | 0.39 |
| Sentence | 1 | 20/100 | 3/35, 8.6% [3, 22] | 0.43 |

With dropout, held-out success equals seen. Without the name it is 32/105; with 1, 3 and 5 cm of point error it is 29, 23 and 19 of 105. Differences of 4 in 35 are noise. **Split v1 results are rough** (leaked through other tasks' scenes and decor) and are left out.

### 2.5 Who writes the command

Same checkpoints and seeds as perfect commands, 3 smoke tasks. *Snap* moves the agent's point to the nearest simulator candidate (a control, not a deployable fix). *p2* is the clean-label 2D points policy with the P-2 drawing; *tw* is the twin-trained one.

| Commander | Sentence | Structured text | 2D points (old labels) | p2 | tw | Grasp error, median |
|---|---|---|---|---|---|---|
| Perfect | 62/150 | 67/150 | 84/150 | 37/60 | 26/60 | 0 |
| Rules + SAM 3, no LLM | 63/150 | 64/150 | 60/150, 40% [33, 48] | | | 3.7 to 5.7 cm |
| Pointing model (perfect words) | | | 80/150, 53% [45, 61] | | | 0.5 to 3.7 cm |
| Qwen3-VL-8B | 9/60 | | | 7/60 (snap 22) | 9/60 (snap 14) | 15.3 cm |
| Qwen3-VL-32B | 8/60 | | | 6/60 (snap 20) | 9/60 (snap 16) | 17.7 cm |
| Qwen3.8-Flash-Next | 9/60 | | | 14/60 (snap 25) | 14/60 (snap 19) | 14.4 cm |
| **Full system:** Flash-Next + canonical words + pointing model | 27/60, 45% [33, 58] | | 30/60, 50% [38, 62] (perfect 32) | 35/60, 58% [46, 70] | 23/60, 38% [27, 51] | 1.6 to 1.8 cm |

One training seed in every row. The 150-episode rows use 50 seeds per task; the 60-episode rows use 20, so intervals are about ±12 points.

- **Canonicalizer:** a word-only map in `run_skill` from the agent's name to the training names restores the drawer to 37/50 for all three wordings (from 17, 21, 0). Sentence policies need the side word kept (stripped: 10/50 vs 24/50); the full-system version keeps it.
- **Agent strength:** all three agents point 14 to 18 cm off, outside tolerance. 32B adds nothing over 8B; Flash-Next helps only on pick-place (8.5 cm). All say "left/right drawer handle", so the sentence row is flat.
- **Pointing model:** a small head on DEM's frozen image and text encoders, trained on simulator labels from split-v2 training kitchens only; images and words at test. Unseen objects: 2.8 cm median, 98% within 10 cm (87 scenes).
- **Rules + SAM 3** match perfect commands for text formats (same words); drawn points lose 24, all from pointing (drawer 23/27 within 10 cm, 2/23 beyond).
- **The full-system row** (540 episodes, 2.4 LLM calls, about 4.5k input tokens, 7 to 9 LLM seconds per episode) is within 3 of 60 of perfect commands on every checkpoint. Words fix the sentence (9 to 27); the pointer fixes p2 and tw (words alone 18 and 14) and beats the snap everywhere. Caveat: canonicalizing pick objects reads the scene's object category list (names only) from episode metadata.

---

## Open for Adi

**Claims that need your decision**
1. **Which headline.** Candidates: (a) "agent says what, a small local pointer says where" (full-system row: perfect-command success at about 5k tokens per episode, one seed); (b) "points, not words, select among look-alike objects" (twins and swap, 3 seeds); (c) "name dropout lets a small policy handle objects it has no name for" (split v2 val, 3 seeds). Draft recommendation: (a) as the frame, (b) and (c) as evidence, once the gaps close.
2. **Gate 1 wording** (`docs/decisions_needed.md` item 11): count decided episodes (87%, passes) or all episodes (30%, fails). Both go in the paper.
3. **System benchmark split** (item 9): pretrain kitchens (William's) or the target split our policy trained on.
4. **The three-way comparison is not yet a result:** (a) has 7 episodes on one task, (c) equals (b), composites are 0 everywhere. A Track A claim today is about cost and behaviour, not success.
5. **Format table scope:** the 3-task study (points lead on the drawer), the 18-task rows (sentence leads), or both.

**Gaps that need more seeds or the locked test half**
- Table 2.5 is one training seed; the full-system row needs seeds 1 and 2 and fresh episode seeds.
- Split v2: locked test half (36 scenes) unused; no-dropout and sentence rows one seed; Stove and Sink pools unscored.
- A clean-label 3-seed format study (P-2 drawing), and structured-text and 3D twin runs for the Dec 13 number, are not trained.
- 18-task rows are one seed each. Structured text 300k: 2 of 18 tasks scored. DP: 100k, 17 tasks.
- System rows: 10 episodes per cell. Depth-noise runs: one seed each, mixed-noise run queued.

**Concurrent work we must differ from** (`docs/related_notes.md`)
- **GR00T 2 agentic section:** language vs language plus 2D points, 2B model, frontier agent (55.6 to 83.3). We retrain five formats, measure tolerance, use local open agents.
- **X-Harness (2611.34778):** 470k rollouts over frozen checkpoints, including local 27B to 35B agents. "Local" is not new; per-format retraining, "small" and tolerance are.
- **Atomic Policy (2611.32813):** points from a separate pointer (MolmoPoint-8B) steer per-phase policies. Nearest to our full system; we add matched-language controls, per-format retraining, a sub-0.5B policy.
- **BAPL (2611.32238)** trains the policy for the agent's hand-off and reports commander-swap cost; **SEAR (2610.18792)** finds agents rarely call a learned tool (our v2 call rate, 7/30, is the same effect).
