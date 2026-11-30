# Daily report: Sun Nov 29, 2026, 9 pm

All counts are episodes; intervals are 95% Wilson. Full numbers in docs/research_journal.md (entries Nov 29 15:00 to 20:55) and docs/findings.md.

## Most surprising
1. **Multi-step chains die at the seam, and the cause is the arm pose.** In 2-step chains of tasks the policy already does, step 2 after a passed step 1 succeeds 1/64; alone it succeeds 49/108. Seam factor about 0.03 (the concurrent paper 2610.10810 reports 0.55 on average, 0.37 worst case). Step 2 fails just as often after a failed step 1, so it is not the earlier step's outcome: step 2 starts with the hand 44 to 61 cm from where its demos start. Homing the arm between steps raises it to 16/61 = 26% [17, 38], seam factor about 0.6. Seed 2046 is the first chain of the session to finish all 3 steps.
2. **MeanFlow learns with Xiatao's recipe.** Batch 256, 2000-step warmup, lr held at 1e-4: 78/300 at 20k (drawer 41/100, microwave 32/100, pick-place 5/100), from 4/300 without warmup. The cause of the earlier failure is the schedule (cosine to 0, no warmup) plus fine-tuning the vision tower; written up as a finding.
3. **Point-map input survives unseen kitchens far better than text.** In kitchens with new layout and new style, points_3d_dist keeps 64% of its training-kitchen success and points_3d 62%, against 29% for the sentence (20k smoke checkpoints, 150 episodes each). That supports the 3D input for the real arm.

## Track A: the system
**Worked**
- **Homing before hand-off** (no LLM, 150 paired episodes each): agent hand-off poses 15% to 44%, arm 5 to 20 cm off path 27% to 44%, clean start 48% to 44% (n.s.). On 18 tasks: 35% to 50% (450 paired, p = 2e-8).
- **Finish-the-job:** after a short skill call leaves a drawer or door partly open, re-calling from where the arm stopped finishes 53/57 (93%). Homing first drops it to 28/57.
- **Jitter retries** (small action noise, oracle check): the only retry that helps inside one skill's time, +3.7 points on 18 tasks (900 episodes, 56 gained / 23 lost).
- **Target three-way, first row:** policy alone through HexaShell on William's target seeds 1000-1009: 18/30 [42, 75] (drawer 9/10, pick-place 4/10, microwave 5/10), 62 s per episode. Agent plus policy (prompt v2 and v3, homing on) is running.

**Failed**
- **Agent alone (William's runs, pretrain split):** 0/20 on drawer and pick-place (microwave pending, endpoint 502). 764 s, 38 LLM calls and 870k tokens per episode. It runs out of its 40 replies, not its steps: about 6 real moves against 34 to 63 reachability checks per episode. It never grasps the drawer handle; it holds the pick-place object in 7/10 but never places it. Target drawer so far 0/7.
- **Agent-side robustness on composites** (plan, verify, retry, all; 800 valid episodes after throttling): 0/100 composites in every condition; smoke tasks 19 to 28 of 60 vs 25 plain, none significant. The agent's "done" judgement is wrong 36 of 40 times.
- **Oracle retries with homing:** 39% within one horizon vs 51% re-commanding in place (homing eats the skill's time).
- **Self-improvement round 1:** training on its own successes 125/300 vs 137/300 for the same extra steps on demos only. The surprise inside it: 5k more low-lr steps alone add 7 points (115 to 137); a refresh of the 18-task policy is queued.
- **Homing inside HexaShell** (seeds 1010-1019): v3 3/30, v3 + home 7/30, p = 0.22. Not a homing effect: 21/22 homings ran at step 0; the agent's choice to call the skill varies too much to see it in 30 episodes.
- **Progress monitor** dropped: its "done" fires on 68% of failures.

**Running for multi-step (Adi's order, 20:30)**
1. Failure breakdown of 30 failed composite episodes by cause (docs/composite_failures.md).
2. Training on varied start states: composite segments, plus MimicGen if RoboCasa v1.0.1 has it for our tasks (checking first).
3. Two-step chains with no reset, reset only on high ensemble disagreement (3 seeds), always reset; paired.
Also: joint-space homing and an oracle base placement (9 chain cells, running); composite fine-tune with per-subtask normalization (running on an H100).

## Track B: the interaction layer
- **Unseen kitchens, factors** (18-task sentence policy, 150 per cell): new style 34% and new layout 39% against 54% target; new objects 52% and new pairings of seen layouts and styles 51% cost nothing. Under new style, 32 of 35 pick-place failures never reach the object.
- **Point-map formats on all-new kitchens:** see surprise 3. B line for A: the real-arm 3D input is also the best bet for kitchens we did not train in.
- **P-4 / P-5 (point noise, name noise)** and the 18-task generalization runs on split v2 are training; first checkpoints scored, summaries when they finish.
- Endpoint sharing fixed: at most 4 requests in flight cluster-wide, with backoff; rate-limited episodes are marked invalid and rerun, not counted as failures.

## Needs Adi
- decisions_needed 8 to 11 (lab facts for the xArm, split for the system table, endpoint, gate-1 definition).
- A request for William, drafted in docs/for_william.md: share the 4-slot limiter folder so his and our agent jobs do not rate-limit each other.
- PR #1 updated for tonight (not merged).

---

# Daily report: Sun Nov 29, 2026, 9 am (supersedes the 04:05 version below)

## Track B: the interaction layer
**Learned since 04:00**
- **Pointing model** (small head on frozen DEM features, trained on simulator labels from training kitchens only, images at test): 3D error on unseen objects (split v2) 2.8 cm median, 98% within 10 cm (seen objects 1.4 cm, 95%); image-blind guess 15.4 cm. Qwen3-VL-8B points 10 to 16 cm off.
- **Points from the pointing model drive the policy almost as well as perfect points**: fs_mse_points_2d 80/150 vs 84/150 perfect, 60/150 rules + SAM 3, 6/30 Qwen3-VL-8B pilot (one seed, 50 eps per smoke task).
- **Swapped twins** (twin on the demo path, true target moved off): points_2d goes to the commanded copy in 91% of committed episodes (51/56); sentence formats go to the on-path twin (112/300 vs 10/300 to the target). Text alone selects by habit; the point selects the referent. About half of episodes reach neither copy, so reaching is the bottleneck (tw_points_2d_40k training to test this).
- **P-3 probe**: the dot is readable from vision tokens in every checkpoint and moves the action toward it (86 to 92% of frames); it loses only when the name disagrees. The lever is training signal, not visibility.
- **Rule-based commander (no LLM)**: text formats equal perfect commands (sentence 63 vs 62, kv_text 64 vs 67 of 150); points_2d 60 vs 84, lost to pointing error (within 10 cm 23/27 succeed on drawer, beyond 2/23).
- **Wording**: a word-only canonicalizer restores points_2d drawer success to 37/50 for every agent wording (from 17, 21, 0). Paraphrase-training runs queued.
- **fsc_points_2d drop explained**: no bug; seeds 0 and 1 trained to ignore the images and the dot (seed 2 normal). Seeds 3, 4 and a drift check at the current code are training.
- **Code review**: two data bugs fixed (sentence_spatial stock scenes, stale Mac code_commit); affected rows rescored or flagged.

## Track A: the system
**Learned since 04:00**
- **Three-way on William's 7 OpenDrawer seeds** (pretrain split, Qwen3.8-Flash-Next): agent alone 0/7, policy alone 2/7, agent plus policy 0/7. The agent calls run_skill in 3 of 7 episodes, late (steps 227 to 600 of 750). Full 30 episodes and a "skill first" prompt variant are running again now that Yale's endpoint is back (it was down about 03:45 to 08:15).
- **Composite tasks (gate 3)**: 0/20 in every condition on 4 tasks (policy alone at two budgets; agent Qwen3-VL-8B plus policy). The agent gets further on non-grasp steps (water on 13/20 vs 1/20), but every chain dies at the first pick-and-carry. Flash-Next composite run waits on the endpoint probe.
- **Xiatao's weights**: two MeanFlow heads for 8 tasks; 62.8% on his tasks through our eval (his own 62.5%), 25.7% over 18 (0 on the 10 unseen tasks); our regression DEM is 65.4% on his 8 tasks. Our inference is correct; our MeanFlow failures are training. MeanFlow ladder with his recipe running.
- **Depth noise** (real-robot track): the zero scores were an eval gap (noise-trained runs scored on clean depth). Each point-map policy works only at its training depth quality (D435-trained: 36/50 drawer at D435 noise; clean-trained: 0 at any noise). Mixed-noise training queued.
- **Diffusion Policy** 18 tasks finished (scores in tables); 3-task 8.2% vs 39.8% DEM sentence.
- **LIBERO**: sentence training running (first scores at 20k submitted), points_2d queued.
- **Self-hosted Flash-Next**: loads on 2 x H200 (64 GiB per GPU), but startup fails in a FlashInfer kernel compile; fix (VLLM_ALLREDUCE_USE_FLASHINFER=0) ready, to submit when 2 GPUs are free.

## Needs Adi
- decisions_needed 11: gate 1 definition (committed episodes 87 to 91%, pass; all episodes 30 to 34%, fail).
- decisions_needed 8, 9, 10: lab facts for the xArm; split for the system table (pretrain vs target); endpoint for agent plus policy.
- William: read access to his episode records and CSV (docs/for_william.md).

---

# Daily report: Sun Nov 29, 2026 (written 04:05)

The 9 pm Sat Nov 28 report was missed: the session sat idle from 18:33 to 03:42 (about 9 h; caffeinate was running, so this was the session, not the Mac; docs/autonomous_log.md, Sun Nov 29 03:42). This report covers everything from Nov 28 18:00 to Nov 29 04:00. All counts are episodes. Intervals are 95% Wilson. "3 seeds" means 3 training seeds. Full numbers: docs/research_journal.md (Nov 29 04:00 entry), results/paper_tables.md.

## Track B: what the policy can take as a command (format science)

### Learned
- **Gate 1 (twin conflict): met on decided episodes.** After training on twin scenes, the 2D point picks which identical copy is grasped: in 45 of the 52 episodes where the gripper reached either copy, it went to the pointed twin (86.5% [75, 93], 3 seeds: 91, 79, 88%). The sentence policy went to the twin in 6 of 65. Caveat: 98 of 150 episodes reached neither copy, so the point was followed in 30% [23, 38] of all episodes. At L3 with the point on the target, points_2d scores 50/150 (33.3%), sentence 21/150 (14.0%), sentence with a spatial word 29/150 (19.3%).
- **Gate 2 (held-out objects, split v2): met on the val half.** points_2d trained with 30% name dropout scores 28/105 (26.7%) on held-out objects against 83/300 (27.7%) seen, a ratio of 0.96 (seeds 1.00, 1.18, 0.69). Without name dropout the ratio is 0.39 (4/35, 1 seed). For the sentence it is 0.43 (3/35). Point error hurts held-out success: 29, 23 and 19 of 105 at 1, 3 and 5 cm. Dropping the name does not: 32/105.
- **Name dropout removes the name dependence.** points_2d namedrop (old labels): name dropped 77 vs 75 of 150 perfect, point dropped 46. The 3D-point-token policy with dropout ignores its point (87 vs 89) and works with no command (77 of 150).
- **No-command control:** sentence 42.0 to 1.8% (189 to 8 of 450), points_2d 49.1 to 18.0% (221 to 81 of 450), points_3d 19.3 to 4.0% (1 seed). Every format loses 15 points or more, which the Dec 13 number requires. The Dec 13 gap itself is still not measurable: only points_2d has twin-trained checkpoints.
- **Diffusion Policy baseline is far below DEM:** 74/900 (8.2%) on the 3 tasks at 20k, 3 seeds, against 39.8% for the DEM sentence. On 18 tasks it is 9.8% at 100k (83/850, 17 tasks scored).
- **18 tasks at 250k (1 seed each):** sentence 448/900 (49.8%), points_2d 422/900 (46.9%), kv_text 321/900 (35.7%). On all 18 tasks the points gain from the smoke tasks does not show.
- **Twin training also raises cross-class point following**, to 31/100 on stock scenes (from 0 to 10 of 50). Reported separately from the gate.

### Not trusted (stopped and flagged)
- fsc_points_3d_dn_d435 1/300 and fsc_points_3d_dist_dn_d435 0/300 (depth-noise 3D points, test-time labels): exactly zero at every step and sweep mode, while training loss fell normally. Probably an evaluation fault. The clean fsc_points_3d runs now training will tell.
- fsc_points_2d (test-time labels): 16 points below old-label points_2d at 15k (134/450 vs 207/450, 3 seeds). This is over the 15-point surprise line, so it needs a check before any use.

### Running (8 GPUs busy, 04:00)
fsc_points_3d, fsc_points_3d_dist, fsc_points_3d_rgb, fsc_points_2d_p2, dp_all18 (to 300k), fs_mse_points_2d_all18 (271k of 300k), fs_mse_sentence_all18_seed1, hx_agent_policy (prompt v2, all 30 episodes). CPU: kv_text_all18 300k scoring, tw_points_2d seed 1/2 sweeps, gen_v2 nd0 sweeps, fsc_points_2d sweeps, rename and canonicalizer sweeps, MeanFlow ladder.

### Not run
- The locked test half of split v2 (only val used).
- Twin runs for kv_text and 3D points (needed for the Dec 13 number).
- kv_text no-command control.

## Track A: the system (agent plus policy)

### Learned
- **Three-way comparison on William's 7 OpenDrawer seeds (pretrain split, Qwen3.8-Flash-Next):** agent alone 0/7 [0, 35] (William), policy alone 2/7 [8, 64] (7/30 on all 3 tasks), agent plus policy 0/7 [0, 35].
- Agent plus policy costs 935 s wall, 35 replies, 711k input and 102k output tokens per episode on average, against 81 s for the policy alone. No money spent: the model is Yale-hosted.
- **Why (c) fails** (docs/system_benchmark.md, new section): the model tries to grasp the handle by hand first (SAM 3 find, measure, goto, drive; 1 to 7 blocked moves per episode). It names run_skill early in its reasoning but calls it in only 3 of 7 episodes, each late: at steps 227, 600 and 287 of 750, with 140 to 400 steps left for the policy, and always after moving the base. Endings: reply limit 3, step budget 3, no tool call 1 (replies cut off at the 8192-token cap).
- **Composite, policy alone:** PrepareCoffee 0/20 [0, 16]. The progress checks pass the replay test (3/3). Every chain stops at the first step, the mug pick from the cabinet. Gate 3 is not met. Agent plus policy on composites has not been run.

### Running
- hx_agent_policy: prompt v2 on all 30 episodes (3 tasks x 10 seeds). Prompt v3 ("skill first") is queued behind it (job 35034870).
- A composite agent loop (the LLM plans subtasks and sends sentences to the policy) is being built by another helper.

### Not run
- (c) on PickPlaceCounterToCabinet and TurnOnMicrowave.
- Agent alone tokens and seconds: William's records in /home/wpg7 are not readable from our account.

## Next
1. Check the fsc anomalies: the depth-noise zeros, then the 16-point drop with test-time labels.
2. Train tw_kv_text and tw_points_3d (3 seeds each) to make the Dec 13 number measurable.
3. Run prompt v3 and a fixed handover (home the arm, restore the base pose, give the policy at least 600 steps) on the same 7 seeds.
4. Composite agent plus policy on PrepareCoffee, 20 scenes (gate 3).
5. Score split v2 test scenes only when the final runs are chosen.

## Needs Adi
- Gate 1 has two readings: 86.5% of decided episodes (meets the 50% bar) or 30% of all episodes (does not). Which one the gate uses decides whether gates 1 and 2 both pass. Gate 3 is still open, so no frontier-API request yet.
- Merging to main, and the paper's final claim, wait as before (docs/decisions_needed.md).
