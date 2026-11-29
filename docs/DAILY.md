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
