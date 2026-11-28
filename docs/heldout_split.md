# Held-out object split

## Version 2 (current; built Nov 28 2026, `python -m policy.heldout v2-build`)
Adi, Nov 28: the split leak blocks the generalization headline. Fix: one held-out set applied to all tasks' scenes, near-twins excluded, and test scenes dropped where a familiar object sits in the target's usual spot. Results on version 1 are labelled rough.

### The two leaks in version 1
1. Held-out objects appeared in other tasks' training scenes (as distractors); v1 filtered only PickPlaceCounterToCabinet.
2. Every kitchen holds object meshes placed as fixtures ("decor": spice jars, shakers, cups, oil and vinegar bottles, soap dispensers, scales, fruit bowls). They are in the model XML, not in ep_meta `object_cfgs`, so v1 never saw them. v1 held out cinnamon and salt_and_pepper_shaker, which nearly every training scene shows.

### Rules
- **Scene objects:** every object in ep_meta `object_cfgs` plus decor from the model XML (`v2-catalog`, 7 to 21 objects per demo, 9126 demos over the 18 tasks).
- **Candidates:** target categories of the pick-like tasks (107). Rejected: decor and near-twins of decor (20, e.g. mug, cup, honey bottle, water bottle); a task's only target (sandwich_bread, mug); contents of bundle decor that is in over 40% of a smoke task's scenes (fruit_bowl: all fruit; utensil_set, utensil_rack, knife_block: utensils and tools) and their near-twins; any category (or near-twin) in more than half of one task's scenes. 58 candidates remain.
- **Held out (seed 0, fraction 0.20, 12 categories):** bar, beer, bell_pepper, broccoli, cereal, colander, fish, jug, mayonnaise, mushroom, sponge, teapot.
- **Near-twins (removed from training only, never held out themselves):** bar_soap (of bar); liquor, wine (of beer, RoboCasa alcohol group); jug_wide_opening (of jug); ketchup, mustard, condiment_bottle (of mayonnaise). Rules: one name contains the other, same last word, difflib ratio >= 0.8, a synonym list, a shared mesh, or a RoboCasa group of at most 4 categories.
- **Training:** a demo of any of the 18 tasks is kept only if no scene object (target, distractor, container, decor) is held out or a near-twin.
- **Test pool:** pick-like demos whose target is held out. A pool scene is dropped if a familiar object (a category seen in some training scene, decor included) lies within 10 cm (3D, robot base frame, frame 0) of the task's usual target spot (median frame-0 target position over that task's training demos) or of the held-out target. The target's own support (`obj_container`, e.g. the plate it starts on) and the destination (`container`, e.g. the pan) are exempt: they are part of the task. Before this exemption the rule dropped all 61 PickPlaceCounterToStove scenes; after it, the rule drops none in any task (checked; the unit test confirms the rule fires when the case occurs).
- The pool is split in half: val (for choosing) and test (locked).

### Counts (training kept / total; pool val / test)
| Task | Train | Pool val / test |
|---|---|---|
| PickPlaceCounterToCabinet | 292 / 502 (smoke training file: 265, last 50 demos also out) | 35 / 36 |
| PickPlaceCounterToStove | 440 / 501 | 30 / 31 |
| PickPlaceSinkToCounter | 377 / 501 | 22 / 23 |
| PickPlaceDrawerToCounter | 416 / 501 | 0 |
| OpenDrawer | 391 / 514 (smoke: 349) | 0 |
| TurnOnMicrowave | 486 / 543 (smoke: 442) | 0 |
| CloseFridge | 298 / 513 | 0 |
| OpenCabinet | 328 / 500 | 0 |
| TurnOnSinkFaucet | 315 / 506 | 0 |
| The other 9 tasks | all demos | 0 |
Total lost from training: 1238 of 9126 demos (13.6%).

### Files (`$SCR/splits/`)
`objsplit2_train_smoke.json`, `objsplit2_train_all18.json`, `objsplit2_val.json`, `objsplit2_test.json` (eval `--demo-scenes` format), `objsplit2_full.json` (rules, near-twins, usual spots, exclusions with reasons, counts). The first build (before the support exemption) is kept in `v2_first_build/`; its training files are identical.

### Known limits
- The bundle-decor rule removes fruit and utensils from the held-out candidates, so the test covers packaged foods, vegetables, fish and kitchenware, not fruit.
- Smoke-task generalization runs score only the PickPlaceCounterToCabinet val half (35 scenes); a paper number needs the 36 test scenes and, for more power, the 18-task training file with Stove and Sink pools.

### Test-set use log (append one line per use of objsplit2_test.json)
- (none yet)

## Version 1 (leaky; results labelled "rough (leaky split v1)")
Held-out categories drawn from PickPlaceCounterToCabinet targets only (15%), only that task filtered, decor not considered. Files `$SCR/splits/objsplit_{train,val,test}.json`. Runs: f5_mse_points_2d_objsplit, f5_mse_sentence_objsplit (both stopped early).
