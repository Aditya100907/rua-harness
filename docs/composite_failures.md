# Why composite episodes fail: 30 episodes classified by first failure (Nov 29)

Standing orders "Multi-step first", task 1. Labels: `results/2026-11-29_composite_failure_labels.csv` (one row per
episode). Scripts: `scripts/composite_failure_trace.py` (rerun with traces), `scripts/composite_failure_classify.py`
(rules below). Simulator state is used here for diagnosis only.

## What was run

- **Sample.** The policy-alone composite runs of the 18-task sentence checkpoint (`fs_mse_sentence_all18`, step
  300k, MSE head), horizon budget (the composite's horizon split over the demo's subtasks in proportion to their
  length), scenes = composite demo episodes 0-19 of each task (`results/2026-11-29_policy_only_composite_pa_horizon_*`).
  All 100 of those episodes failed. I took 6 per task by a fixed rule, demo episodes 0, 3, 6, 9, 12, 15 (every third,
  chosen before looking at outcomes), for the 5 composites we run: DeliverStraw, StackBowlsCabinet, KettleBoiling,
  WashLettuce, PrepareCoffee. 30 episodes.
- **Rerun with traces.** No trajectories had been saved, so each episode was rerun through the same code path
  (`policy.composite.run_chain`, same checkpoint, budget, scene, atomic normalization statistics, no `RUA_SEG_STATS`)
  with a hook that records, every step: hand position, base pose, finger joints, every object's position, a grasp flag
  per object (RoboCasa `check_obj_grasped`), and every door, drawer, knob and handle joint; plus left and wrist camera
  frames every 50 steps and at each seam. **All 30 reruns reproduce the original run's stage flags exactly.** The demo's
  own saved simulator states were traced the same way (which object it grasps and which joint it moves in each
  subtask, where its hand is at each subtask start, where its base goes). CPU day jobs 35124296, 35124754, 35126664
  (6 died at asset load and 6 were killed for memory; all reran cleanly), 35125066 (demo traces).
- **Agent plus policy.** The full-system runs (Flash-Next agent + the same policy, journal Nov 29 15:30) saved no
  trajectories, and rerunning them needs the shared Yale endpoint slots. Not rerun. Instead, a plan-level reading of
  their 100 sentence episodes from the CSV logs is at the end.
- **Not run:** points checkpoints, the composite fine-tune, other budgets, the agent runs with traces.

## Taxonomy (fixed before labeling; first matching rule wins, applied to the first failed step)

A step's goal: pick = target object grasped and raised 3 cm; fixture or press = the composite's own stage flag
(`policy.composite` progress checks); place = its stage flag; NavigateKitchen = base within 0.3 m and 0.5 rad of the
demo's base at the step's end. The "key point" is the demo's hand position where it first closes the gripper in that
step (or, with no close, where the hand is farthest from its start); for picks it moves with the object.

| cause | rule |
|---|---|
| init_error | crash, or the rerun's start differs from the demo's |
| navigation | NavigateKitchen step fails, or the demo moves the base more than 0.15 m in this step and the policy moves it less than half that, target not reached |
| undone_later | an earlier step's goal was met but no longer holds |
| seam_pose | not the first step, hand more than 0.15 m from the demo's hand at this step's start (base frame), target not reached |
| wrong_target | target not reached, and the hand grasped another object, or (fixture step) moved another fixture |
| never_reaches | hand never within 6 cm of the key point |
| grasp_miss | reached, no grasp / joint moved under 10% of the demo's motion / no press |
| partial | fixture moved 10-50% of the demo's motion |
| grasp_drop | grasped but never raised 3 cm, or the picked object is not in hand when the place step starts |
| place_miss | carried into the place step, released outside the goal |
| done_undone | goal met during the step, not at its end (skill kept going) |
| other | none of the above |

One rule was tightened after the first 18 episodes, before the final labels: pushing an object or bumping a cabinet
door on the way during a pick counted as `wrong_target`; it is now collateral contact, kept in the detail of
`never_reaches` (2 PrepareCoffee episodes moved). Two covariates are recorded for every first failure: whether the
key point (in the robot base frame at the step's start) lies inside the range of the matching atomic task's 200 demos
(nearest atomic key point within that cloud's own 95th-percentile spacing), and the hand's offset from the demo's hand
at the step start.

## Breakdown (30 episodes, 95% Wilson intervals)

| cause | DeliverStraw | StackBowls | Kettle | WashLettuce | Coffee | all | % [95% CI] |
|---|---|---|---|---|---|---|---|
| never_reaches | 0 | 0 | 6 | 5 | 6 | 17/30 | 57 [39, 73] |
| navigation | 6 | 0 | 0 | 0 | 0 | 6/30 | 20 [10, 37] |
| seam_pose | 0 | 2 | 0 | 1 | 0 | 3/30 | 10 [3, 26] |
| grasp_drop | 0 | 3 | 0 | 0 | 0 | 3/30 | 10 [3, 26] |
| wrong_target | 0 | 1 | 0 | 0 | 0 | 1/30 | 3 [1, 17] |
| grasp_miss, partial, place_miss, done_undone, undone_later, init_error, other | 0 | 0 | 0 | 0 | 0 | 0/30 | 0 [0, 11] |

- **Where:** the first step fails in 26/30 (87% [70, 95]). The 4 that pass step 1 (StackBowls 0, 9, 12: small bowl
  picked; WashLettuce 3: water on) fail at step 2.
- **The arm's start pose is not the problem at step 1:** step 1 starts from the demo's own state, and the hand is
  0.1-3.8 cm from the atomic demos' median start (atomic demos' own spread 2.5-2.8 cm, 95th percentile). What differs is where the
  target is relative to the robot. The key point is outside the atomic range in 21/30 first failures (70% [52, 83]):
  - DeliverStraw: the drawer's grasp point is 0.15-0.27 m from the base; atomic OpenDrawer demos have it at 0.47-0.73 m
    (5th-95th percentile). The composite demo backs the base up 0.39-0.58 m inside "open the drawer". The policy moves
    the base 0.00-0.01 m: under atomic OpenDrawer statistics its base action dims are dead (journal Nov 29 12:14).
  - PrepareCoffee: the mug sits in a cabinet, 0.47-0.55 m away; atomic CoffeeSetupMug has the mug on the counter at
    0.21-0.36 m (nearest atomic key point 0.49-0.54 m away). The hand is closest to the mug in the first 0.1 s, then
    moves away; it bumps a cabinet door in 2 of 6.
  - KettleBoiling: the kettle is at a normal distance (0.60-0.81 m; atomic 0.55-0.82 m) but in a direction no
    PickPlaceCounterToStove demo uses (nearest atomic key point 8-12 cm away; spacing 4.4 cm). The hand is closest at
    the start (0-1.3 s) in 4 of 6 and never gets within 18 cm.
- **In-distribution failures:** WashLettuce's faucet is inside the atomic range in 4 of its 5 `never_reaches` (WL 15 is
  just outside, 3.5 vs 3.2 cm) and the hand starts in range, yet it stops 6-14 cm short of the handle in all 5. The
  atomic TurnOnSinkFaucet rate is 44-50% (ladders, Nov 29); the composite rate is 1/20 (original runs). The sentence
  differs ("turn on the water in the sink", the demo's subtask label, vs the atomic training wording); untested.
  StackBowls' two grasp-without-lift (rise 1 and 6 mm) and one drop are also in range.
- **Never seen:** done-then-undone, partial actuation, wrong drawer. No episode got far enough for a "the skill does
  not stop" failure: in policy-alone runs a step has a fixed time slot and no step finished early enough to be undone.

## Examples (contact sheets: left camera | wrist, every 150 steps plus each seam; full frames on Bouchet under `$ROOT/runs/composite_failures/<task>_epNN/frames/`)

1. **Navigation inside a manipulation step. DeliverStraw 3** (`docs/img/composite_failures/DeliverStraw_ep03.jpg`).
   "Open the drawer in front of the robot": the drawer is 0.18 m in front; the demo reverses 0.52 m first. The policy
   never moves the base, reaches toward the cabinet front (closest 0.30 m at 31.6 s) and the drawer stays shut.
   Step 1 had 35 s (699 steps) of the episode's 127 s.
2. **Never reaches, target placed where no atomic demo puts it. KettleBoiling 0**
   (`docs/img/composite_failures/KettleBoiling_ep00.jpg`). The kettle is 0.74 m away to the side of the stove. The
   hand is nearest at 0.6 s (0.67 m) and then folds away over the stove; gripper closed on nothing at the end.
3. **Wrong object. StackBowlsCabinet 3** (`docs/img/composite_failures/StackBowlsCabinet_ep03.jpg`). "Pick up the
   smaller bowl": it grasps the larger bowl (bowl2); the smaller one is 0.21 m from the hand at its closest. Atomic
   training never contrasts "smaller" and "larger".
4. **Seam pose while carrying. StackBowlsCabinet 12** (`docs/img/composite_failures/StackBowlsCabinet_ep12.jpg`).
   Step 1 picks the smaller bowl. At the seam (25.8 s) the hand holds it 0.31 m from where the demo's hand is at that
   point; "place the smaller bowl in the cabinet" then never brings it within 0.31 m of the demo's release point.
   No atomic demo starts with an object in hand.
5. **In range, still short. WashLettuce 12** (`docs/img/composite_failures/WashLettuce_ep12.jpg`). Faucet handle inside
   the atomic range (nearest atomic key point 0.8 cm away; spacing 3.2 cm), hand comes to 6.0 cm of the handle at 6.9 s and does not turn it.

## What each cause implies

| cause (n) | (a) training on varied start states | (b) reset / homing | (c) navigation |
|---|---|---|---|
| never_reaches, target outside atomic range (13: Kettle 6, Coffee 6, WL 1) | **yes**: the start is fine, the target's place relative to the robot is new. Needs data with those placements: composite subtask segments (the composite demos themselves), not only perturbed arm starts. MimicGen pretrain data (17 atomic tasks) varies object placement, so may help Kettle; it has no in-cabinet mug | no: the arm already starts at home | partly: the agent could drive the base so the target lands where atomic demos have it (Kettle); not for an in-cabinet mug |
| navigation inside a step (6: DeliverStraw) | yes if trained on composite segments with per-subtask statistics, which keep the base dims alive (fine-tune `compft_sentence_all18_60k_segstats` running) | no | **yes**: a base move before "open the drawer" (back off 0.4-0.6 m) would put the drawer where OpenDrawer demos have it |
| seam_pose (3: StackBowls 2 while carrying, WL 1) | **yes**: mid-task states, including an object already in hand; homing cannot fix a carried bowl | only for the WL case (empty hand after the faucet; homing brought step 2 back on the sink chain, journal 18:50) | no |
| grasp_drop (3, StackBowls) | little: start and target are in range; grasp quality of the skill | no | no |
| wrong_target (1, StackBowls "smaller") | composite segments teach "smaller/larger"; or the agent sends a point (points policy follows the point on twins, Nov 29 04:00) | no | no |
| never_reaches in range (4, WashLettuce) | unclear: in-distribution by position; check the sentence wording first (canonical atomic words) | no | no |

Reading: at most 16/30 (53% [36, 70]) are failures a policy trained on varied start states could plausibly fix
(13 target-placement + 3 seam), 6/30 (20% [10, 37]) need base motion (navigation by the agent, or a policy whose base
dims are alive), 7/30 (23% [12, 41]) are skill failures from in-range starts, and 1/30 is grounding. Homing (b) is
relevant to at most 1 of 30: at step 1 the arm is already home, and the seam cases mostly carry an object. This
matches Adi's order that homing is a fallback, and points the varied-starts work at the target's placement relative to
the robot and at object-in-hand starts, not only at arm pose.

## Agent plus policy (full system, 100 sentence episodes; CSV logs only)

Each episode's first skill against the demo's first subtask (journal Nov 29 15:30 runs; every skill ended on its time
limit):
- Right first skill, policy failed it: 67/100 (67% [57, 75]); DeliverStraw 20/20, Kettle 18, Coffee 16, StackBowls 13.
- First skill done (small bowl lifted), a later one failed: 6/100 (StackBowls).
- First skill differs from the demo's: 27/100 [19, 36]. Of these, 20 are WashLettuce, where the agent picks the lettuce
  before turning on the water (a valid order; the pick then failed in all 20); 7 are clearly off-plan (NavigateKitchen
  first on Kettle 2 and Coffee 1, OpenCabinet or a cabinet pick-and-place first on Coffee 3, StackBowls 1).
- So with the agent in the loop, the first failure is the policy failing a reasonable step it was given in 93 of 100
  (67 + 20 + 6), and an off-plan or extra first skill in 7 [3, 14] (OpenCabinet on PrepareCoffee is an extra step:
  the demo's cabinet is already open). The points-format full-system run reads the same (68, 6, 26).

## Next

- The varied-starts training (STANDING_ORDERS task 2) should include composite subtask segments with per-subtask
  statistics, since 13 of 30 first failures are target placements no atomic demo has and 6 need base motion the atomic
  statistics forbid. Score the running `compft_sentence_all18_60k_segstats` fine-tune on the same 30 episodes with the
  same classifier (`python scripts/composite_failure_classify.py --dir ... --orig ...`).
- WashLettuce: rerun the 6 scenes with the atomic TurnOnSinkFaucet sentence for step 1 (one change) to test the wording.
