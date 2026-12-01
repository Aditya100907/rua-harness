# Daily report: Mon Nov 30, 2026, 9 pm (written 21:55, late)

All counts are episodes; intervals are 95% Wilson. Details: docs/research_journal.md (Nov 30 entries), docs/findings.md, docs/autonomous_log.md.
Cluster state is as of about 18:10: Bouchet SSH expired again and needs Duo, and the session stalled 18:10 to 21:31 (logged).

## Most surprising
1. **The policy can learn to home itself between steps.** 25k of fine-tuning with 25% scripted homing episodes: step 2 after a passed step 1, with no reset, 18/71 = 25% [17, 37] against 1/63 = 2% [0, 8] for the base policy on the same 108 scenes, about what an external homing call gives (32%). Step 2 alone unchanged (53%). One seed; seed 1 finished training at 18:00, seed 2 waiting for a GPU.
2. **But it only fixes the seams it was trained on.** From agent hand-off poses, self-homing scores 154/450, the same as the base (156/450); external homing gives 223/450. So run_skill keeps calling homing before a hand-off.
3. **Chain completion is capped by whether the last step is reachable from where the robot stands.** Predicting full 3-step chains from per-step rates fits every homing mode (predicted 2.0-3.6, observed 1-3 of 108-135); only oracle base placement beats it (11/127 and 8/127 vs 3.8), because step 3 alone from the stock pose almost never works (cab drawer 0/52). Without real base placement the ceiling is about 3% of chains.

## Track A: the system
**Worked**
- Self-homing (above). On clean starts (same hand-off protocol, paired 450) it also beats the composite fine-tunes: 270 vs 242 (p 0.013) and 250 (p 0.08). The base policy on that protocol is being scored (35242120).
- 3D point-map seed 1 on target matches seed 0 (151/300 vs 154/300); it keeps 0.73 of that in all-new kitchens. Seed 2 is weak already on target microwave (9/100).

**Failed or negative**
- MimicGen mix costs clean-start skill: 202/450 vs 242-270 for the other fine-tunes (p < 0.01). Literature agrees (research file 109). Relevant to the narrow policy.
- My own bugs today, all found and fixed: every chain job from 16:20 to 18:00 died at the first scene (relative path); masking was silently skipped for point-map training (fixed before the run); three short runs died of out-of-memory on 24 GB cards; narrow-policy 10k/20k saves were never scored (watcher marker). Each is in the log with its fix.

**Running or queued (as of 18:10)**
- Narrow 4-task policy (cab-chain tasks + faucet, human + MimicGen, 150k, about 38k at 18:10 by its rate, not checked), its human-only control (queued, research D6), per-save scoring for both.
- 3D point map + masking (20k), scored on target and all-new kitchens with oracle masks when done.
- Seeds: self-homing 1-2, masked fine-tune 1-2, 18-task 3D seed 1.
- CPU (resubmitted 18:00): chain table on ~395 scenes (home, oracle base), scene-restore control, self-homing + oracle base (D5), each step alone at its oracle base pose (D8), A* base drive at seams (D9).

## Track B: the interaction layer
- Research agent now sets binding directives (Adi, 16:45); D1-D11 are logged in decisions_log and followups 35-40.
- Base mapping variants dropped (Adi, 15:58); the A* path test (D9) uses the oracle goal and only changes the path. Adi can veto it.

## Needs Adi
- Duo for Bouchet (`ssh bouchet true`).
- Narrow policy: I read "4 tasks from the best chain" as the cab chain's 3 tasks + TurnOnSinkFaucet (also covers the fix chain). Say if you meant otherwise.
- PR #1 updated tonight (tests pass), not merged.
