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
