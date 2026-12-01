# Daily report: Tue Dec 1, 2026, 9 am (written 08:32)

Counts are episodes; intervals are 95% Wilson. Details: docs/research_journal.md (Dec 1 entries), docs/findings.md, docs/autonomous_log.md. Three Claude sessions worked overnight: this one (experiments), the research agent (binding directives D1-D43, per your Nov 30 instruction) and a third session that owned the pick-place top-up (D3) and now the 18-task 3D + masks run.

## Most surprising
1. **The 3D point-map command beats the sentence at 18 tasks, and much more in new kitchens and in chains.** Same recipe except the command; seed 0 of each.
   - Target kitchens: 611/900 = 68% vs 451/900 = 50% (paired 234 gained / 74 lost).
   - All-new kitchens (new layouts and styles): 460/899 = 51% vs 219/899 = 24% (289 / 48).
   - Three-step chains, base placed by an oracle: cab 30% vs 13%, fix 33% vs 16%, sink 28% vs 2% (~400 scenes each).
   - Seed 1 agrees (target 61% vs 28%; all-new 44% vs 10%), but see the caveat below.
2. **The fix chain's failure was a physical collision.** The arm dragged on the cabinet door opened one step earlier during the base drive (contact logged in 5/5 long drives). Tucking the arm low before every base drive lifted full fix chains from 10/94 to 31/94 (same policy and code, p = 0.0002). It is now the single seam rule for all chains.
3. **A caveat that needs your eye: sentence seeds 1 and 2 score 20 points below seed 0** (31% vs 51% on target), with higher training loss. No code change found (the cluster's git tags are useless: rsync deploys; every run now records a hash of its training code). The 3D seeds show the same early spread (50k: 270 vs 150 of 600, converging to 68% vs 61% by 150k). A retrain of sentence seed 0 on current code is running and decides it this afternoon. Until then, claims say "seed 0 pair".

## Track A: the system
**Worked**
- 3D chains with an oracle base: see above. With the base placed by perception (pointer + depth) the 3D policy keeps cab 13%, fix 4%, sink 12%, which already ties or beats the sentence policy with an oracle base on cab and sink.
- Place point only needs to be within ~20 cm (pick-place 30/50 perfect, 28/50 at 5, 10 and 20 cm off). A place point from the cabinet face (perception) brings a fully perceived pick-place command to 26/50 vs 18/50 with the pointer's own place point.
- Masked training with oracle masks: new-kitchen gain on 3/3 seeds (sentence 54/54/52 vs 38 of 150); 3D + masks keeps 0.77 of its target score in all-new kitchens.
- Chain steps fail from where the robot stands, not because of the skill: drawer step alone 0/200 from the stock pose vs 54% at the demo base pose.

**Failed or negative**
- Self-homing (policy learns to home itself) helps chain seams it was trained on, not agent hand-offs.
- Pick-place top-up (4x MimicGen pick-place data): +5 points, n.s. Pick-place fails before the lift (86-92% of failures never lift the object; no wrong-object grasps).
- Scene restore at seams, A* paths, re-drive after homing, holding the arm during drives, tucking the arm high: no gain (each logged).
- SAM 3 masks find small objects in only ~50% of calls; with SAM 3 masks the 3D + mask policy fails pick-place.
- Bugs found and fixed overnight (all logged): eval trajectories stored the final object position in every frame (failure classes before Dec 1 are unreliable for drops); evals on GPU nodes had no software rendering (~40 cells rerun); test-time masks were skipped for point-map inputs; relative paths killed chain jobs.

**Running**
- Sentence seeds 0 and 1 retrained on current code (the seed-gap test), 3D 18-task seeds 1-2, 3D + masks (2 seeds), 3D with D435 depth noise in training (real-arm readiness), MeanFlow full run.
- Perception base placement, tuned (cabinet visibility gate + facing snap): fix chain 6/79 so far; the faucet step (policy) now caps the fix chain.

## Needs Adi
- The seed question (above): please look at journal "Red flag: sentence seeds 1-2" and D39 when the retrain lands (~13:00).
- D35/D43 tune perception base placement (pointer + depth); you said "drop base-mapping variants" on Nov 30. I read that as the chain-start map, not seen2; say if you meant both.
- The narrow policy: I read "4 tasks from the best chain" as the cab chain + faucet. It plateaued (pick-place 40%) and is now superseded by the 18-task 3D policy.
- Bouchet SSH works now; when the 8-hour connection lapses I will alert you for Duo.
- PR #1 updated last night; not merged.
