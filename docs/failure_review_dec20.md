# Failure review, Dec 20: T3b, T1b, T2c (15 failed episodes each)

Rules: docs/video_review_rules.md. Episodes chosen before looking: numpy default_rng(20261220).choice over each run's
failed episodes (T3b: t3b_twin_referent_clean_20k cabinet, valid episodes, 15; T1b: mf1b_points_3d_dist_smoke20k_20000,
5 per task; T2c: t2c_pp6_3d_40000, 8 cabinet + 7 sink). Reruns with --state-log --video (jobs 37925002-07): all 45 failed
again (no flips). State-log lines were written first (runs/eval_media/fr20_state_log_lines.txt, scripts/failure_review.py),
then each run's frames were reviewed (35-90 frames per episode, crops at every close), blind to the research labels.
Videos: ~/Desktop/watch/dec20/<run>/ and ~/apollo-lab/runs/eval_media/fr20_<run>/. Frame sheets: ~/apollo-lab/runs/eval_media/fr20_frames/.

## Summary (frame labels)

| run | no_approach | wrong_object | approach_no_close | close_miss | grasp_no_lift | lift_lost | other |
|---|---|---|---|---|---|---|---|
| T3b cabinet (15) | 4 | 4 | 0 | 6 (2 low conf.) | 0 | 1 | 0 |
| T1b drawer (5) | 0 | 0 | 0 | 5 (2 borderline) | 0 | 0 | 0 |
| T1b pick-place (5) | 1 | 0 | 0 | 2 | 2 | 0 | 0 |
| T1b microwave (5) | 4 (1 borderline) | 0 | 1 | 0 | 0 | 0 | 0 |
| T2c cabinet (8) | 2 | 1 | 0 | 4 | 0 | 0 | 1 (knocks box over) |
| T2c sink (7) | 1 | 0 | 0 | 6 | 0 | 0 | 0 |

Findings:
- T2c: no episode had both fingers on the object at any step (state logs: two-finger contact 0 steps in all 15). The
  earlier "reaches, closes, rarely lifts" is "never gets the object between the fingers": closes on air beside or
  above it, or one fingertip on its side. The commanded point equals the object position at s0 (constant).
- T1b drawer: the gripper comes up from below pointing up, fingertips at one end of the handle, closes beside the bar,
  then wanders 500+ steps. Microwave: 3 of 5 never rise to the panel; 2 reach its lower edge with no press.
- T3b (referent-clean: the point and the text both name object B, a different category from the task's object A):
  10 of 15 go to B or its area (6 close on air, 1 lifts B by an edge and drops it at s308, 1 freezes open ~20 cm
  short), 4 go to A (one completes A's task fully), 2 never reach anything. The base drives away in 7.
- Causes: checked only where named above (frames show them); why the policy misses or ignores the point is not checked.

Log and pipeline issues found:
- scripts/failure_review.py: for fixtures, touch_no_actuate fires when the hand is within 0.5 cm of the fixture's BODY
  BOX, with no finger contact (3 drawer episodes mislabelled); any one-finger touch counts as a grasp (6 T2c episodes
  mislabelled grasp_no_lift). The rules were fixed before labelling and are not changed here; frame labels stand.
  Proposed v2 for future reviews: grasp = both fingers; fixture touch = finger contact; approach by distance to the body.
- In referent-clean runs the state log follows only object A: contact and height of the pointed object B are not
  recorded (T3b seed 1017: B lifted and dropped, log says no contact). Proposed: log B's pose, contact and height.
- T2c seed 1012 starts 1.14 m from the target (others 0.31-0.69 m); the base turns from ~s330. Start placement not checked.
- No command marker is drawn in the videos, so no reviewer could confirm from frames that the point is on the right part.
- The T3b reviewer flagged that the pairs are not look-alikes. That is by design in referent-clean runs (B is another
  category and the text names it); the brief said "twin" after the training run's name. Not a pipeline fault.
- Frames clean in all 45 (no frozen, repeated or garbled frames; the scene matches the task).


---

# Frame review, run T3b (referent test), PickPlaceCounterToCabinet, 15 failed episodes

Reviewer: frame-pass subagent, Dec 20 2026. Rules followed: docs/video_review_rules.md. No other labels, notes or research files were read.

## Method
- Episode choice: all 15 failures in the state log (seeds 1000, 1001, 1005, 1012, 1015, 1017, 1024, 1027, 1033, 1034, 1039, 1040, 1042, 1046, 1047). Video ep = seed - 1000. Every episode has 750 frames.
- Cameras: the 512-wide frame is two third-person cameras mounted on the robot base: left half = left base camera, right half = right base camera. Both look forward over the arm from behind and see the same counter from two angles. **There is no wrist camera.** Because the cameras ride on the mobile base, the whole view turns or slides when the base moves.
- Frames per episode: an overview every 30 steps (s0 to s720, plus s735 and s749; 27 frames). Detail crops at 2x to 6x: stride 1 to 15 around the first approach, every logged close, and every lift or drop. The last 30 steps at stride 5 to 15. Every episode had 35 to 60 frames examined. Images are in ~/apollo-lab/runs/eval_media/fr20_frames/t3b/ (`ov_epNNN.png` = overview, `d_epNNN_*.png` = crops).
- Which object is the pointed one: there is no marker in the render, so I could not read it off the frames. I used the start positions in the episode's `_state.npz` (`tpos` = commanded point, constant over the episode; `opos` = original object, moves when that object moves) and the gripper position `gpos` at the logged closes. The object under the hand when the log says the gripper is within a few cm of the point counts as the pointed object. I only looked at that file's positions, not at any labels.
- Automated check over all frames: no exactly repeated frames, no black frames. The largest frame-to-frame changes (ep024 s433, ep042 s519) were checked by eye. They come from fast base rotation, not cuts.

## Episodes

### seed 1000 (ep000)
1. Log: `750 steps; closest to point 4.1 cm (s164), to target 9.6 cm (s96); closes 1: s156 at (0.26,-1.48,0.93) ptr 4.2 tgt 14.7 cm touch n two n L n R n; object height max 0.0 cm at s409, end -0.0 cm; end gripper (0.37,-1.34,0.98) ptr 16.5 tgt 20.0 cm, touching n -> close_miss`
2. Frames: the counter holds a white paper coffee cup (left) and an orange (right), about 25-30 cm apart, plus a potted plant. They are not look-alikes. By the npz heights the orange is the pointed object and the cup the original. From s60 the hand moves right past the cup (s80-s96, gripper beside the cup, which fits tgt 9.6 at s96) and settles over the orange. Right camera s110-s170: the fingers point down just in front of and above the orange, which is hidden behind them. Tight crop s148-s190 (4x): at the close (s155-s159) the two fingers sit side by side above the counter, not around the orange. As the hand lifts away (s174-s190) the orange appears just under and behind the fingertips, untouched, and it is in the same place at s200, s220 and s330. The left camera is blocked by the elbow during the close (s140-s180). From s200 the arm swings up and wanders (s300-s420, hand close to the right camera at s390-s420). From about s450 the base turns left and slides (coffee machine comes into view by s540). From s708 to s749 the view is still (42 near-identical frames), with the arm low in front of the counter and the hand far from both objects.
3. Adds: the pointed object is the orange and the hand reached it. The close is just in front of and above it, on air. The base drives away after s450. Contradicts: nothing.
4. First wrong step: s156. The close is about 3 cm short of the orange in depth, and the fingers do not straddle it.
5. Label: **close_miss** (same as the log).
6. Cause: offset at the close checked (s155-s174 crops). Why it was short: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep000_fail.mp4

### seed 1001 (ep001)
1. Log: `750 steps; closest to point 34.9 cm (s110), to target 0.0 cm (s111); closes 5: s103 at (5.47,-1.72,0.93) ptr 35.0 tgt 0.6 cm touch Y two Y L Y R Y; s248 ... touch Y two n L n R Y; s256 ... touch Y two n L n R Y; s618 ... touch n; s744 ... touch n; object height max 56.3 cm at s187, end 49.2 cm; end gripper (5.60,-2.04,1.47) ptr 69.4 tgt 20.0 cm, touching n -> wrong_object`
2. Frames: gray kitchen with a sink. On the counter: a black ladle (the original, the object that moves), a yellow lemon wedge and a brown soap dispenser near the backsplash. A blue bottle already sits on the open cabinet shelf. The pointed object is 30 cm from the ladle toward the backsplash, so it is the lemon or the dispenser; I could not tell which. They are not look-alikes of the ladle. The hand goes straight to the ladle (s60-s98) and closes on its handle at s103. Right camera s108-s140: the ladle hangs from the fingers. It is lifted (s140-s200), carried up into the cabinet (s220-s256, ladle beside the blue bottle) and released. It lies on the cabinet shelf from s280 to the end (s300, s330, s450, s600 and s749 all show it there). In effect the policy completed the sentence's task with the original object. The lemon and dispenser never move. Later the hand pokes around the faucet over the sink (s600-s640, closes s618 on air) and rises toward the cabinet again (s700-s749, close s744 on air). The base does not move.
3. Adds: the original object is a ladle. It was placed in the cabinet, which explains the end height of 49 cm. The s248/s256 "closes" are the in-cabinet grip and release. Contradicts: nothing.
4. First wrong step: s60-s103, approach to and grasp of the original instead of the pointed object.
5. Label: **wrong_object** (same as the log).
6. Cause: choice of the original object checked (s98-s300). Why it ignored the point: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep001_fail.mp4

### seed 1005 (ep005)
1. Log: `750 steps; closest to point 30.1 cm (s124), to target 20.0 cm (s0); closes 1: s124 at (2.76,-4.00,0.93) ptr 30.1 tgt 20.0 cm touch n ...; object height max -0.0 cm at s9, end -0.0 cm; end gripper (2.73,-3.73,0.93) ptr 42.4 tgt 20.0 cm, touching n -> no_approach`
2. Frames: dark kitchen with a cream toaster oven. On the counter: a gray rectangular block (sponge-like) left of the oven, and a brown round item (cookie or coaster) in front of the oven. The hand goes left (s60-s105) and settles on bare counter in front of the gray block (s105-s135, left camera). It closes there at s124 on nothing: no object is between the fingers, and both objects sit in their s0 places at s170. It then rises over the oven (s170-s240), swings toward the camera (s300-s345, hand very close to the right camera), and goes below the counter front (s345-s375, fingers by the drawer fronts). From s560 it stretches low across the counter front edge. It stays still from s624 to s749 (65 near-identical frames). The base does not move.
3. Adds: the close is on empty counter between the objects, with no object near it. The arm drops below the counter edge and stalls there. Contradicts: nothing.
4. First wrong step: about s90-s105, when the hand heads to an empty spot about 30 cm from the point.
5. Label: **no_approach** (same as the log).
6. Cause: not checked (it is not clear what the hand aimed at).
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep005_fail.mp4

### seed 1012 (ep012)
1. Log: `750 steps; closest to point 97.6 cm (s0), to target 20.0 cm (s0); closes 1: s304 at (3.17,-0.56,1.05) ptr 175.6 ...; object height max 0.0 cm at s4, end 0.0 cm; end gripper (1.60,-0.71,0.83) ptr 295.0 tgt 20.0 cm, touching n -> no_approach`
2. Frames: the robot starts facing a double sink. Small red and blue items stand on the backsplash ledge between the basins. By the npz the two objects are 0.8-1.1 m from the gripper at s0, so the scene starts with them out of arm's reach. From s30 the base turns left continuously: toaster and paper towel at s90-s150, blueberry bowl at s180. It then drives along the counter (s240-s390) to a toaster and a brown bottle under a window, where the hand reaches beside the toaster (s300-s380, close at s304 on air). After that the base keeps sliding (s400-s749). At s630-s749 the hand is low at the left edge of the left camera. The toaster's changing look is the camera moving, not the toaster: its pose relative to the counter and window is the same at s300 and s749. The arm never comes near the commanded point. The log's end distance (2.95 m) means the base drove about 2 m further away.
3. Adds: the objects start out of reach, and the base turns and drives away from them instead of toward them. Contradicts: nothing.
4. First wrong step: s30, when the base starts turning away. The start position itself is about 1 m from the objects.
5. Label: **no_approach** (same as the log).
6. Cause: base driving away checked (s30-s390). Why: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep012_fail.mp4

### seed 1015 (ep015)
1. Log: `750 steps; closest to point 6.5 cm (s182), to target 20.0 cm (s0); closes 3: s173 at (2.85,-0.25,0.93) ptr 7.0 tgt 20.0 cm touch n ...; s528 at (2.82,-0.61,0.85) ptr 43.5 ...; s656 at (2.81,-0.61,0.84) ptr 43.8 ...; object height max 0.0 cm at s514, end 0.0 cm; end gripper (2.81,-0.61,0.84) ptr 43.9 tgt 20.0 cm, touching n -> no_approach`
2. Frames: wood kitchen with a blue toaster oven. On the counter: a small brown croissant-like item (left, by a wooden cabinet post), and a gray kettle- or jug-like item with a handle in front of the oven. The low croissant matches the pointed point's height and position. The hand goes left to the croissant (s140-s196). Left camera 3x: the fingertips cover the croissant's spot during s160-s196, and the close at s173 is right over it. Right camera: the elbow hides the hand during s150-s200. At s215 the fingertips are just above the croissant as the hand leaves. The croissant has not moved (same pixel position at s0, s215, s240 and s250), so the fingers closed on air at or just beside it. After s240 the hand drops below the counter top to the front edge over the dishwasher or oven door (s360-s540; closes s528 and s656 on air, z 0.85). It is nearly still there to s749, with a small base shift between s540 and s656. The kettle is never touched.
3. Adds: the hand did reach the pointed object (it went to the croissant, not the kettle). After the miss it parks below the counter edge. Contradicts: the log label no_approach. The frames show an approach and a close over the pointed object, 6.5-7 cm by the log.
4. First wrong step: s173, a close on air at the croissant.
5. Label: **close_miss**. This differs from the log's no_approach: the hand is at the pointed object and closes there. The log's 7 cm is above its approach threshold, but the frames show the hand over the object.
6. Cause: close on air checked (object unmoved, s173-s250). Why the fingers missed: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep015_fail.mp4

### seed 1017 (ep017)
1. Log: `750 steps; closest to point 4.1 cm (s150), to target 4.4 cm (s77); closes 2: s135 at (1.01,-3.19,0.93) ptr 5.4 tgt 10.8 cm touch n two n L n R n; s140 at (1.01,-3.19,0.93) ptr 4.7 tgt 11.4 cm touch n ...; object height max 0.0 cm at s29, end 0.0 cm; end gripper (0.97,-2.96,1.40) ptr 53.9 tgt 20.0 cm, touching n -> close_miss`
2. Frames: white kitchen. On the counter: a green snack packet (the pointed object; the gripper is 5 cm from the point at the closes) and a red apple (the original, which never moves), plus a utensil crock. The hand goes to the packet (s77-s130). Crops at 4x, s128-s143: the packet stands tilted with one edge between the fingers, and at s135-s140 the fingers pinch that edge. From s160 the packet travels with the hand: it is lifted at s170-s200 and carried up toward the underside of the wall cabinet (s215-s305), hanging below the fingers (s230-s305). Stride 1, s300-s316: the packet hangs from the hand at s300-s307, slips out at s308-s309, falls at s310-s312, and lands flat beside the apple at s314-s316. It stays there to the end (s330, s400, s500, s600 and s749). The hand stays up under the cabinet with nothing in it from s320 to s749. The base shifts slightly after s500.
3. Adds: **the pointed object was grasped, lifted about 30-40 cm and carried toward the cabinet, then dropped at s308.** Contradicts: the log says `touch n` at both closes, object height 0.0 and close_miss. The frames clearly show a grasp and a lift. The npz shows `opos` (original) is unchanged while the packet moves, so the log's touch and height fields follow the original object only. They are blind to contact with or lifting of the pointed object. This is a gap in the log, not in the frames.
4. First wrong step: s308, when the packet slips out of the fingers before reaching the cabinet. The weak point is the s135-s140 grasp: it pinched only the packet's edge.
5. Label: **lift_lost**. This differs from the log's close_miss: the frames show a grasp, a lift and a drop.
6. Cause: edge-only pinch grasp checked (s128-s143). Slip at s308 checked (stride 1). Whether the gripper opened or the packet slid out: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep017_fail.mp4

### seed 1024 (ep024)
1. Log: `750 steps; closest to point 27.1 cm (s154), to target 0.0 cm (s101); closes 6: s150 at (4.05,-0.97,0.93) ptr 27.2 tgt 0.8 cm touch n ...; s280 ...; s296 ...; s496 ...; s632 ...; s640 ...; object height max 0.0 cm at s103, end -0.5 cm; end gripper (1.67,-1.94,0.77) ptr 283.7 tgt 20.0 cm, touching n -> wrong_object`
2. Frames: wood kitchen beside an electric stove. On the counter: one lemon (the original; npz says it moved 4 cm) and a utensil crock. About 25 cm behind it near the backsplash is a tiny yellow-green speck, 2-3 px even at 6x zoom (s240, s360). It may be the pointed object, but I could not identify it. The hand goes to the lemon (s60-s170, right camera) and covers it during s90-s160. At s180 the lemon is just under the fingertips. The s150 close is on air beside it. By s200-s280 the lemon sits within a few px of its s0 spot, which fits the 4 cm nudge. The arm then wanders (s180-s390) and closes high on air. From s390 the base turns fast (s420: toaster oven and knife block; s450: sink; s480-s540: another counter) and drives across the kitchen. It ends in the middle of the floor facing a fridge and stove (s720-s749), 2.8 m from the point. The frame jump at s433 is continuous rotation, not a cut.
3. Adds: the hand went to the lemon (the original). The pointed object is too small to make out in this render. The base wanders a long way. Contradicts: nothing.
4. First wrong step: s60-s101, approach to the original.
5. Label: **wrong_object** (same as the log).
6. Cause: approach to the original checked (s90-s180). Why: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep024_fail.mp4

### seed 1027 (ep027)
1. Log: `750 steps; closest to point 12.3 cm (s223), to target 11.2 cm (s95); closes 8: s166 ... s174 ... s181 ... s189 ... s197 ... s205 (+2 more) all at (0.29,-2.19,0.93) ptr 13.0-13.5 tgt 16.7-17.1 cm touch n ...; object height max 0.0 cm at s236, end 0.0 cm; end gripper (1.92,-2.73,0.65) ptr 183.5 tgt 20.0 cm, touching n -> no_approach`
2. Frames: dark counter with a gray microwave. On the counter: a silver bowl of grains (left; low, matching the pointed point's height) and a small brown carton (right, in front of the microwave; taller, so the original). The hand goes left to the bowl (s95-s140). From s160 to s236 it sits just in front of and to the right of the bowl's rim, fingers at counter level outside the bowl. It closes and opens about every 8 steps (s166-s223; 8 closes in crops at stride 3-8) without moving, and the frames are near-still from s160 to s218. The bowl does not move (s0 vs s236). Neither object moves at any point. From s420 to s450 the base turns, then drives out of the kitchen corner to an island with a sink and fruit bowl (s480-s749). The hand stays far from the objects to the end.
3. Adds: the hand did go to the pointed object (the bowl, not the carton). The 13 cm is to the bowl's center; the hand is at the rim. The closes repeat in place, a stuck grasp loop. Contradicts: partly the log's no_approach. The hand is at the pointed object's rim, though 13 cm from its center.
4. First wrong step: s166, the first close on air outside the rim, followed by repeats.
5. Label: **close_miss** (lower confidence). The log says no_approach because 13 cm from the center is over its threshold. The frames show the hand at the edge of the pointed bowl, closing repeatedly on air.
6. Cause: close outside the rim checked. Why it repeats: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep027_fail.mp4

### seed 1033 (ep033)
1. Log: `750 steps; closest to point 57.8 cm (s211), to target 20.0 cm (s0); closes 2: s296 at (1.03,-1.59,0.93) ptr 88.7 ...; s384 at (0.98,-1.71,0.77) ptr 87.9 ...; object height max 0.0 cm at s9, end 0.0 cm; end gripper (2.71,-3.38,0.78) ptr 317.9 tgt 20.0 cm, touching n -> no_approach`
2. Frames: wood kitchen. On the counter: a small silver object in the middle, a potted plant, oil bottles and a purple bottle. The hand never comes down to the counter. It swings right at mid-height (s20-s110) while the base starts backing away (s100-s180: more cabinet fronts come into view and a coffee machine appears). From s240 the base turns and drives off. By s540 the cameras face a bare wall, and by s600-s749 the robot is in a corner beside a fridge, still. No object moves.
3. Adds: the base reverses and drives into a corner; the arm never reaches down. Contradicts: nothing.
4. First wrong step: about s100, when the base backs away before any approach.
5. Label: **no_approach** (same as the log).
6. Cause: base drive-off checked. Why: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep033_fail.mp4

### seed 1034 (ep034)
1. Log: `750 steps; closest to point 9.9 cm (s179), to target 20.0 cm (s0); closes 1: s174 at (5.06,-0.20,0.93) ptr 10.1 tgt 20.0 cm touch n ...; object height max 0.0 cm at s14, end 0.0 cm; end gripper (4.67,-0.66,1.07) ptr 70.6 tgt 20.0 cm, touching n -> no_approach`
2. Frames: dark counter. Objects: a wine bottle (left; tall, so the original) and a small flat round waffle- or cookie-like item (right; low, matching the pointed point). The hand goes right (s60-s150) and comes down over the waffle. Right camera 2.7x: the hand covers the waffle during s150-s195, and the close at s174 is right over it. At s210-s225 the waffle shows at the fingertips as the hand rises, at exactly its s0 pixel spot, so the fingers closed on air above or beside it. From s360 the arm folds low near the counter front (s390-s749) with the hand by the base. It is nearly still there to the end. The bottle never moves. The base does not move.
3. Adds: the hand reached the pointed object and closed over it on air. Contradicts: the log's no_approach (10 cm is over its threshold, but the hand is on the object).
4. First wrong step: s174, a close on air above the waffle.
5. Label: **close_miss** (differs from the log; same reason as ep015).
6. Cause: close on air checked (object unmoved). Height or offset of the fingers: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep034_fail.mp4

### seed 1039 (ep039)
1. Log: `750 steps; closest to point 5.5 cm (s120), to target 8.0 cm (s97); closes 6: s115 at (2.44,-0.29,0.93) ptr 5.5 tgt 9.3 cm touch n ...; s280, s288, s368 at z 1.41-1.46 ...; s549, s555 at (2.69,-0.61,0.94) ...; object height max 0.0 cm at s7, end 0.0 cm; end gripper (2.37,-1.22,0.70) ptr 99.5 tgt 20.0 cm, touching n -> no_approach`
2. Frames: crowded counter with a kitchen scale, red tomato can, paper-towel holder, garlic bulb at the holder's base, yellow and brown jars, a small bottle, and a bread roll inside the open wall cabinet. The two objects are 18 cm apart; I did not identify the original. The hand reaches in behind the can (s60-s135). Left camera 2x: at s110-s130 the fingertips are at the garlic bulb, just right of it. Right camera: the fingers are over the area right of the towel holder at s105-s125. The garlic, can, scale and jars are all in their s0 places at s150-s200 and s549, so the s115 close is on air beside the garlic. The arm then rises into the open cabinet (s240-s420; closes s280, s288 and s368 on air at z 1.4). That is the place motion done with an empty hand. It comes back down (s450-s560; closes s549 and s555 low on air). From s600 the base turns right toward the stove (s630-s749) and the arm folds low. No object moves.
3. Adds: the hand reached the pointed area (garlic bulb, 5.5 cm by the log) and closed on air. The policy then went through the cabinet placing motion with nothing in the hand. Contradicts: the log's no_approach (5.5 cm is a near hit).
4. First wrong step: s115, a close on air beside the garlic.
5. Label: **close_miss** (differs from the log). Which object the garlic is (pointed or a third one) has low confidence, because the counter is crowded.
6. Cause: close on air checked. Empty-hand place motion checked (s240-s420). Why the fingers missed: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep039_fail.mp4

### seed 1040 (ep040)
1. Log: `750 steps; closest to point 33.4 cm (s185), to target 2.3 cm (s170); closes 1: s195 at (4.38,-0.41,0.94) ptr 33.9 tgt 5.1 cm touch n ...; object height max 0.0 cm at s362, end 0.0 cm; end gripper (4.17,-0.83,1.47) ptr 89.1 tgt 20.0 cm, touching n -> wrong_object`
2. Frames: white kitchen with a sink. Objects: a jar with a blue lid (the original; the hand is at 2.3 cm), a potted plant behind it, a beer bottle, a soap dispenser and a paper towel. A roast-chicken-like item sits on the open wall cabinet's shelf. I did not identify the pointed object; it is 39 cm from the jar. The hand goes to the jar (s150-s210, right camera 2.3x). The fingers sit beside the jar's lid and close there at s195. The jar is not lifted: it is in the same place at s230, s290 and s362. The arm then rises to the open cabinet (s330-s720). The empty hand hangs at the cabinet's right edge for about 400 steps with little motion. The chicken item on the shelf is never touched (left camera s330-s749). It retracts at s731-s749. The base does not move.
3. Adds: the hand went to the original jar, missed it, then hovered at the cabinet with an empty hand. Contradicts: nothing.
4. First wrong step: s150-s170, approach to the original.
5. Label: **wrong_object** (same as the log).
6. Cause: approach to the original checked. Why: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep040_fail.mp4

### seed 1042 (ep042)
1. Log: `750 steps; closest to point 23.0 cm (s96), to target 0.0 cm (s54); closes 2: s91 at (0.35,-1.06,0.93) ptr 23.1 tgt 1.0 cm touch n ...; s407 at (1.15,-1.60,1.18) ...; object height max 0.0 cm at s6, end -0.0 cm; end gripper (1.69,-0.86,0.63) ptr 161.5 tgt 20.0 cm, touching n -> wrong_object`
2. Frames: green-cabinet kitchen with a gas stove. On the counter: a red skewer-like item of red beads (the original; npz says it moved 5 cm), a small golden pretzel- or snack-like item further back (likely the pointed object, 29 cm away), a coffee machine and a utensil crock. The hand goes to the red item (s40-s100, left camera 2.4x), fingers at it during s85-s100, and closes there at s91. At s0 the red item lies diagonally. From s140-s160 it stands more upright, and it stays that way at s360 and s480. It was pushed or turned, not lifted. The golden item never moves. From about s500 the base turns fast (jump at s519 is rotation, checked at stride 1) and drives into a corner facing a cabinet door and fridge. It stays nearly still there from s582 to s749 (50 near-still frames).
3. Adds: the original was pushed and turned at the close, which matches the log's 5 cm move even though touch is n at the logged closes. The base drives into a corner. Contradicts: a small one. The log has no touch at any close, but the frames show the original moved during s91-s140. The contact probably happened between logged close steps.
4. First wrong step: s40-s54, approach to the original.
5. Label: **wrong_object** (same as the log).
6. Cause: approach to and nudge of the original checked. Why: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep042_fail.mp4

### seed 1046 (ep046)
1. Log: `750 steps; closest to point 21.8 cm (s749), to target 20.0 cm (s0); closes 0: none; object height max 0.0 cm at s230, end 0.0 cm; end gripper (4.04,-0.37,0.94) ptr 21.8 tgt 20.0 cm, touching n -> no_approach`
2. Frames: brick kitchen. On the counter: a yellow ball or lemon (left), a toaster, a knife block, and a small orange carrot-like item right of the toaster. The gripper moves from x 3.88 to 4.04, toward the point at x 4.11, so the hand heads to the carrot side and the carrot is probably the pointed object. The hand goes right and down in front of the toaster (s60-s150). It stops just left of and in front of the carrot with open fingers and stays there from about s150 to s749, about 600 steps with almost no motion (right camera s150-s749 nearly the same). It never closes. The carrot and the ball never move. The view drifts slightly (s480-s749, microwave display creeps into the left camera), so the base moves a little.
3. Adds: the hand freezes about 20 cm short of the pointed object, open. Contradicts: nothing.
4. First wrong step: about s150, the arm stalls before reaching the object.
5. Label: **no_approach** (same as the log; 22 cm is too far to count as an approach).
6. Cause: the stall is seen in the frames. Its cause: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep046_fail.mp4

### seed 1047 (ep047)
1. Log: `750 steps; closest to point 8.7 cm (s170), to target 6.3 cm (s96); closes 3: s164 at (3.63,-0.25,0.95) ptr 9.2 tgt 9.9 cm touch n ...; s312 at z 1.46 ...; s320 at z 1.46 ...; object height max 0.0 cm at s236, end -0.0 cm; end gripper (4.02,-1.05,1.27) ptr 101.2 tgt 20.0 cm, touching n -> no_approach`
2. Frames: white kitchen. Objects: a wooden rolling pin (behind and left of a black toaster) and a small dark metal tin (in front of the toaster), both low, so the npz heights do not tell them apart. The hand goes between the paper-towel stand and the toaster (s96-s180). At the s164 close the fingers are at the rolling pin's right end, at about the same distance from both objects (log 9.2 and 9.9 cm). Both objects are in their s0 places at s200-s380, so the close was on air. The arm rises to the wall shelf of spice jars (s240-s360; closes s312 and s320 on air at z 1.46, an empty-hand place motion). It comes down (s390-s450). From s450 the base turns left and drives along to the stove (s510-s749), with the hand low at the right edge.
3. Adds: the close is on air between the two objects. An empty-hand place motion follows. The base drives off. Contradicts: the log's no_approach in part (9 cm, hand at the rolling pin's end). I could not tell from the frames which object the hand was going for.
4. First wrong step: s164, a close on air between the objects.
5. Label: **close_miss** (low confidence; the log says no_approach). Which object it aimed at: not determined.
6. Cause: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t3b/PickPlaceCounterToCabinet_ep047_fail.mp4

## Counts (my labels, 15 failures; no reruns involved)
| label | n | seeds |
|---|---|---|
| close_miss | 6 | 1000, 1015, 1027*, 1034, 1039, 1047* |
| no_approach | 4 | 1005, 1012, 1033, 1046 |
| wrong_object | 4 | 1001, 1024, 1040, 1042 |
| lift_lost | 1 | 1017 |
| approach_no_close, grasp_no_lift, held_not_placed, touch_no_actuate, other | 0 | |

\* = low confidence.

The log's counts were no_approach 8, wrong_object 4, close_miss 3. Six of my labels differ from the log:
- 1015, 1027, 1034, 1039, 1047: no_approach becomes close_miss. The hand reaches the pointed object (5.5-13 cm) and closes on air. The log's approach threshold is stricter than what the frames show.
- 1017: close_miss becomes lift_lost. A real grasp and lift that the log does not register.

Main pattern:
- In 10 of 15 the hand goes to the pointed object or its area: 6 close on air next to it, 1 grasps and drops it, 1 stalls short of it, and 2 (1005, 1033) never reach anything.
- In 4 of 15 it goes to the original (sentence) object. In ep001 it fully completes the sentence's task with the original (ladle into the cabinet).
- Seven episodes have long base drives or turns away from the work area (1000, 1012, 1024, 1027, 1033, 1042, 1047). In 1012, 1024 and 1033 the robot ends metres away.
- In 3 episodes (1039, 1040, 1047) the arm goes through the cabinet placing motion with an empty hand after a missed grasp.

## Pipeline checks
- **Pointer marker:** none is visible in any frame. The commanded point is not rendered.
- **"Twin" objects are mostly not look-alikes.** The pairs I could identify are cup vs orange (1000), ladle vs lemon or dispenser (1001), packet vs apple (1017), bowl vs carton (1027), bottle vs waffle (1034), jar vs another object (1040), red skewer vs golden snack (1042), carrot vs ball (1046). Only 1024 (lemon and a tiny yellow speck) and maybe 1047 (two small low objects) could be called similar. If the test is meant to use near-identical twins, the scene generator is not placing them. If "twin" means any second object, this is fine. Worth checking against the T3b design.
- **Scale or visibility:** in ep024 the probable pointed object is a 2-3 px speck even when the arm is not in the way. It may be very small or badly scaled. Not checked further.
- **Log fields follow only the original object:** touch L/R/two and object height track the original (`opos`). In ep017 the pointed packet was grasped, lifted and dropped, while the log shows touch n, height 0 and close_miss. `tpos` in the state npz is constant over the episode (a fixed point, not a tracked object). So no log field can show that the pointed object was touched or lifted. Suggest adding pointed-object pose, contact and height to the state log.
- **Frames:** no repeated or black frames in any video. The large frame jumps (ep024 s433, ep042 s519, ep000 s430, ep027 s449) are fast base rotation, checked at stride 1 for 1024 and 1042. Long near-still runs are stalls: ep000 s708-749, ep005 s624-689, ep027 s160-218, ep042 s582-632, and ep046 nearly still from s150 to s749.
- **Scene and camera:** each video shows one consistent kitchen. The two halves are the left and right base cameras; there is no wrist camera. The objects at s0 match the npz start layout in every episode (same relative positions).

---

# Frame review, run T1b (MeanFlow, 3D target command, 20k steps): 15 failed episodes

Reviewer followed docs/video_review_rules.md. No other labels, notes or research files were read.

**Episode choice:** I did not choose the episodes. The caller fixed the set at 5 failures per task (seeds listed below), and I reviewed all of them.

**Videos:** 2 cameras side by side, 256x256 each. Both are external views mounted at the robot's shoulders: left half = left-shoulder view, right half = right-shoulder view. There is no wrist camera.

**Log source:** each log line below is copied from fr20_state_t1b.txt. I also read the per-episode `_state.npz` arrays (gripper position `gpos`, `grip` sign) for step timing only, not labels.

**Frames looked at:** every episode got the following, all under fr20_frames/t1b/:
- an overview every 30 steps (every 25 for the microwave task), with both cameras;
- crops at 1.6x to 4x around the closest approach and every close, at stride 2 to 6;
- the last 30 steps at stride 3.

That is 40 to 90 frames per episode.

**What "tgt 0.0" means for fixtures:** for a drawer, "tgt" is the distance to the drawer's whole body box. A value of 0.0 means the gripper is inside that box (in front of the drawer face). It does not mean contact. In every drawer episode the contact flags are all "n".

---

## OpenDrawer

### seed 1005 (ep005)
1. Log: `750 steps; closest to point 7.5 cm (s168), to target 0.0 cm (s138); closes 1: s158 at (2.59,-4.62,0.71) ptr 9.0 tgt 0.0 cm touch n two n L n R n; fixture joint move max 0.000; end gripper (1.46,-5.28,0.70) ptr 134.8 tgt 20.0 cm, touching n -> touch_no_actuate`
2. Frames: the scene is a dark marble wall with a toaster oven on the counter. The target drawer is the one with the horizontal handle directly under the counter in the left view. Two vertical cabinet-door handles sit below it.
   - s30 to s90: the hand drops low and to the left.
   - s100 to s170: the gripper points straight UP and sits under the drawer's right end. In the left view (zoomed 3.5x, s140 to s179) the fingertips are just below and right of the handle's right end, not around the bar. In the right view the open fingers are below the right end of the handle, and they close at about s155 to s158 on air under the handle end.
   - The handle and drawer front stay in the same pixel position from s100 to s214, so nothing moved.
   - s170 to s190: the hand drops straight down out of view.
   - s390 to s450: the arm swings far to the left, with the gripper out of frame.
   - s480 to s749: the arm stays folded low in front of the base, and the gripper is mostly out of view. The last 30 steps show small arm motion and no change to the drawer.
   - Checked and not seen: base motion (the scene is static in both views across the whole episode), collisions, render faults.
3. Frames ADD: the gripper orientation is vertical, approaching from below, so the fingers cannot straddle the horizontal bar. The close at s158 is on air beside the handle end. After s190 the arm wanders far from the drawer (gripper 1.1 m sideways by the end). Frames CONTRADICT the log label: "touch_no_actuate" implies a touch, but the log's own contact flags are all n and the frames show no contact. The label comes from tgt 0.0, which means inside the drawer box, not contact.
4. First wrong step: about s100, when the hand arrives under the handle pointing up instead of facing the drawer. The close on air follows at s158.
5. Label: **close_miss**. This differs from the log (touch_no_actuate) because there was no contact in the log flags or the frames.
6. Cause: wrong approach orientation (pointing up from below the handle). Checked (frames s100 to s170, both views).
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/OpenDrawer_ep005_fail.mp4

### seed 1013 (ep013)
1. Log: `750 steps; closest to point 15.8 cm (s440), to target 6.6 cm (s437); closes 2: s55 at (2.45,-1.01,1.35) ptr 82.3 tgt 20.0 cm touch n two n L n R n; s435 at (2.12,-0.74,0.77) ptr 16.6 tgt 6.6 cm touch n two n L n R n; fixture joint move max 0.000; end gripper (3.18,-1.42,0.63) ptr 143.5 tgt 20.0 cm, touching n -> no_approach`
2. Frames: white kitchen with a cooktop. The target drawer (horizontal handle) is under the counter left of centre in the left view, with two vertical door handles below it.
   - s40 to s67: the gripper is high at the counter edge, beside the cooktop (right view). The s55 close happens in the air there, at a height of 1.35 m.
   - s100 to s364: the hand comes down and lies sideways across the cabinet doors below the drawer, wandering left and right at door-handle height (s148 to s340) for about 250 steps.
   - s388 to s450: the gripper rises, points UP, and brings its fingertips to just below the right end of the drawer handle. It closes at s435 with the handle not between the fingers (zoom s420 to s450, 2.5x).
   - The handle does not move.
   - s480 to s749: the arm moves off to the right and stays low, out of view.
   - The last 30 steps are quiet. The base and scene are static, and there are no render faults.
3. Frames ADD: about 250 steps of wandering over the door fronts below the target before the one real attempt. The same up-pointing approach under the handle end as in ep005. Partly CONTRADICTS the log's no_approach: in the image the hand does reach the handle end. The log puts the close 6.6 cm from the drawer box and 16.6 cm from the point, so the hand was likely a few cm in front of the face; the frames cannot resolve depth.
4. First wrong step: s100 to s364, wandering below the target. The decisive miss is the s435 close.
5. Label: **close_miss**, borderline. The log says no_approach; I changed it because the frames show the hand at the handle end at the close.
6. Cause: up-pointing approach, close beside the handle end. Checked (s420 to s450). Why it wandered for 250 steps: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/OpenDrawer_ep013_fail.mp4

### seed 1033 (ep033)
1. Log: `750 steps; closest to point 18.3 cm (s117), to target 6.6 cm (s115); closes 5: s112 at (0.62,-1.36,0.88) ptr 18.9 tgt 7.4 cm touch n two n L n R n; s168 at (0.79,-1.21,0.90) ptr 21.2 tgt 17.3 cm touch n two n L n R n; s188 at (0.82,-1.18,0.91) ptr 23.7 tgt 20.0 cm touch n two n L n R n; s617 at (1.68,-2.29,0.83) ptr 152.1 tgt 20.0 cm touch n two n L n R n; s622 at (1.71,-2.19,0.85) ptr 147.8 tgt 20.0 cm touch n two n L n R n; fixture joint move max 0.000; end gripper (1.77,-1.94,0.80) ptr 137.1 tgt 20.0 cm, touching n -> no_approach`
2. Frames: granite counter over dark wood cabinets.
   - s60 to s117 (right view, 2x): the gripper points UP with its fingertips at the drawer row. The fingertips are left of and below the dark horizontal handle's left end, roughly one handle-length away. The close at s112 is on air.
   - s120 to s126: the hand slides down and right.
   - s150 to s198: the arm swings across with its wrist joint facing the camera, in front of the cabinets. The gripper leaves the right view, and the closes at s168 and s188 are off-frame.
   - s300 to s749: the arm moves to the right side and stays low. The closes at s617 and s622 are 1.5 m from the point and out of view.
   - The handle does not move at any point. The base and scene are static, there are no render faults, and the last 30 steps are quiet.
3. Frames ADD: the same up-pointing approach from below. The one attempt (s112) is beside the handle, not on it. Frames neither confirm nor contradict the distances; the log's 7.4 cm from the drawer box fits "near but off".
4. First wrong step: s72 to s112, arriving beside and below the handle with an upward-pointing gripper.
5. Label: **close_miss**, borderline. The log says no_approach; I changed it because the close at s112 happens at the drawer face, near the handle.
6. Cause: off-target, up-pointing approach. Checked (s72 to s114, right view). Why it never retried: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/OpenDrawer_ep033_fail.mp4

### seed 1050 (ep050)
1. Log: `750 steps; closest to point 3.7 cm (s199), to target 0.0 cm (s151); closes 1: s187 at (0.65,-0.93,0.75) ptr 5.1 tgt 0.0 cm touch n two n L n R n; fixture joint move max 0.000; end gripper (1.49,-0.73,0.95) ptr 91.6 tgt 20.0 cm, touching n -> touch_no_actuate`
2. Frames: white counter with a sink, dark cabinets below.
   - s80 to s208 (right view, 2.2x and 4x): the gripper points straight UP from below. Its fingers (seen edge-on as one blade) reach the right half of the horizontal drawer handle from underneath, overlapping the bar and its right standoff in the image.
   - About s176 to s198 (4x zoom): the hand holds still under the handle and closes at s187. Neither the handle nor the drawer moves.
   - s216 to s232: the hand drops away.
   - s240 to s749: the arm stays low in front of the cabinets and the gripper wanders. The last 30 steps are quiet.
   - The base and scene are static, and there are no render faults.
3. Frames ADD: the clearest case of the "point up, come from below" approach. The fingers reach the bar's level, but with this orientation they cannot close around a horizontal bar on a vertical face. No contact is seen, which matches the log flags (n). Frames CONTRADICT the log label touch_no_actuate, as in ep005: no touch is logged or seen.
4. First wrong step: s96, arriving under the handle pointing up.
5. Label: **close_miss**. This differs from the log (touch_no_actuate) because there was no contact.
6. Cause: wrong approach orientation. Checked (s176 to s198 zoom).
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/OpenDrawer_ep050_fail.mp4

### seed 1075 (ep075)
1. Log: `750 steps; closest to point 7.0 cm (s207), to target 0.0 cm (s157); closes 1: s208 at (1.99,-0.64,0.84) ptr 7.2 tgt 0.0 cm touch n two n L n R n; fixture joint move max 0.012; end gripper (1.49,-0.97,0.74) ptr 57.3 tgt 20.0 cm, touching n -> touch_no_actuate`
2. Frames: navy cabinets with gold handles, a toaster on the counter.
   - s100 to s212 (left view, 2.2x): the gripper again points UP and climbs toward the right end of the gold horizontal drawer handle.
   - s180 to s212: the fingertips are at the handle's right end and standoff, with the bar not between them.
   - Right view (s190 to s223): the open fingers are near the handle's left part from this angle, then close at s208.
   - The handle shows no visible shift between s204 and s220. The log's fixture move of 0.012 is not visible at this resolution.
   - s228 to s252: the hand drops away.
   - s540 to s720: the arm stretches far left, low along the cabinet fronts, with the gripper out of the left view.
   - The last 30 steps are quiet. The base and scene are static, and there are no render faults.
3. Frames ADD: the same up-pointing approach, and later wandering of the stretched-out arm. Frames CONTRADICT touch_no_actuate as for ep005 and ep050 (no touch flags). The 0.012 joint motion may be a graze, but it is not visible.
4. First wrong step: s100 to s180, approaching from below.
5. Label: **close_miss**. This differs from the log (touch_no_actuate) because there was no contact.
6. Cause: wrong approach orientation. Checked (s180 to s212). Source of the 0.012 joint move: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/OpenDrawer_ep075_fail.mp4

---

## PickPlaceCounterToCabinet

### seed 1027 (ep027)
1. Log: `750 steps; closest to point 5.0 cm (s78), to target 0.0 cm (s74); closes 5: s68 ... ptr 5.1 tgt 0.2 cm touch Y two Y L Y R Y; s70 ... ptr 5.1 tgt 0.1 cm touch Y two Y L Y R Y; s198 ... ptr 61.2 tgt 20.0 cm touch n; s614 ... ptr 12.5 tgt 0.7 cm touch n; s679 ... ptr 14.7 tgt 1.7 cm touch n; object height max 0.3 cm at s747, end 0.2 cm; end gripper (0.41,-1.78,1.17) ptr 18.1 tgt 3.3 cm, touching n -> grasp_no_lift`
2. Frames: the object is a small cream jar or bottle with a dark cap, standing in front of the toaster oven's left front corner.
   - s50 to s80: a top-down gripper comes down with its fingers around the upper part (cap and shoulder) of the jar.
   - s68 to s70: the fingers close. Both pads are on the cap region (4x zoom, left view).
   - s82 to s96: the hand rises and moves right. The fingers slide off the top, and the jar stays standing in place without moving.
   - s150 to s390: the arm rises high and wanders above the oven. The s198 close is in the air.
   - s420 to s749: the hand comes back and pushes horizontally into the toaster oven's front window, above the jar. The closes at s614 and s679 happen there; the jar is just below and untouched.
   - Last 30 steps: the gripper stays in the oven opening and the jar stays upright.
   - The base is static. The gripper may be passing into the oven front; I did not check whether it penetrates.
3. Frames ADD: the grasp was on the cap and top only, and the jar slipped out on the lift at s82 to s88. The late phase is a long poke into the toaster oven, not a second grasp. Consistent with the log (both fingers touching at s68 and s70, maximum height 0.3 cm).
4. First wrong step: s68 to s70, closing high on the cap. The slip shows at s82.
5. Label: **grasp_no_lift**, same as the log.
6. Cause: grasp too high, on the cap, then slip. Checked (s64 to s96 zoom).
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/PickPlaceCounterToCabinet_ep027_fail.mp4

### seed 1029 (ep029)
1. Log: `750 steps; closest to point 43.6 cm (s7), to target 20.0 cm (s0); closes 5: s26 ... ptr 48.9; s30 ... ptr 49.4; s56 ... ptr 57.4; s681 ... ptr 62.7; s688 ... ptr 63.5 (all touch n); object height max 0.0 cm at s405, end 0.0 cm; end gripper (3.36,-1.27,0.88) ptr 86.8 tgt 20.0 cm, touching n -> no_approach`
2. Frames: the counter holds a toaster oven, a translucent glass in front of the oven's left side, a cream rolling-pin-like item at the oven's right, and a knife block.
   - s6 to s56: the hand goes up and in front of the toaster oven's door, at about 1.24 m. The closes at s26, s30 and s56 are on air in front of the oven.
   - s120 to s290: the arm drops low to the right and lies across the counter edge.
   - s300 to s749: the arm folds and wanders around the right side, partly below counter level. The closes at s681 and s688 are near the cabinet fronts on the right.
   - No object moves at any point. The base is static, and the last 30 steps show the arm swinging low.
   - I could not tell from the frames which object is the target. The log position, 34 cm toward -x at 0.99 m, fits the glass, but there is no marker to check this against.
3. Frames ADD: the hand never goes near any object at counter level. The early closes are on air in front of the oven. Consistent with the log.
4. First wrong step: s7. The hand heads up and to the oven door instead of to the object.
5. Label: **no_approach**, same as the log.
6. Cause: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/PickPlaceCounterToCabinet_ep029_fail.mp4

### seed 1037 (ep037)
1. Log: `750 steps; closest to point 7.0 cm (s105), to target 2.2 cm (s95); closes 7: s103 ... ptr 7.1 tgt 2.3 cm touch n; s113 ... ptr 7.0 tgt 2.6 cm touch n; s404, s417 (~112 cm); s713, s717 (~138 cm) (+1 more), all touch n; object height max 0.0 cm at s696, end 0.0 cm; end gripper (1.62,-3.64,1.21) ptr 134.6 tgt 20.0 cm, touching n -> close_miss`
2. Frames: the object is a lime or yellow-green fruit on the counter, right of an espresso machine.
   - s84 to s117 (right view, 2x): a top-down gripper sits immediately left of and above the lime. The finger pair is beside the fruit, not around it, and closes at s103 and s113 on air next to it.
   - s120 to s129: the hand rotates and lifts away. The lime does not move.
   - s150 to s240: the arm goes high (home-like pose), then back down near the espresso machine at s240.
   - s270 to s749: the arm stays low, out of view. The late closes are far away.
   - The lime stays in the same spot through s749. The base is static, there are no render faults, and the last 30 steps are quiet.
3. Frames ADD: the fingers were offset sideways by about one finger width. Consistent with the log.
4. First wrong step: s95 to s103, a lateral offset at the close.
5. Label: **close_miss**, same as the log.
6. Cause: lateral offset at the close. Checked (s84 to s117).
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/PickPlaceCounterToCabinet_ep037_fail.mp4

### seed 1086 (ep086)
1. Log: `750 steps; closest to point 3.3 cm (s75), to target 0.0 cm (s71); closes 6: s92 ... ptr 7.4 tgt 0.0 cm touch Y two Y L Y R Y; s97 ... ptr 8.6 tgt 0.0 cm touch Y two Y; s240, s244 (~52 cm); s434, s735 (~135 cm), touch n; object height max 0.6 cm at s73, end -5.5 cm; end gripper (3.30,-1.38,0.91) ptr 126.6 tgt 20.0 cm, touching n -> grasp_no_lift`
2. Frames: the object is a white cup or can standing on a wooden counter.
   - s64 to s112 (right view, 1.8x): the gripper comes down over the cup with its fingers on the upper part, and closes at s92 and s97 (both fingers in contact per the log).
   - s112 to s124: the hand pulls up and back. The cup stays on the counter, upright, shifted slightly toward the hand.
   - s124 to s254: the cup stands alone while the arm goes high (s150 to s270).
   - s270 to s284: the arm comes down and sweeps across in front of the cup, hiding it.
   - s286: the cup reappears lying on its side and stays tipped to the end (s290 to s749). This explains the log's end height of -5.5 cm.
   - The base is static and there are no render faults.
3. Frames ADD: the log's "end -5.5 cm" is a knock-over by the arm at about s284 to s286, long after the failed grasp. The contact itself is hidden behind the wrist. The initial failure is a grasp high on the cup that does not hold.
4. First wrong step: s92 to s97, a grasp near the top. The cup is left behind at s118.
5. Label: **grasp_no_lift**, same as the log. Separately, the cup was knocked over at about s285.
6. Cause of the slip: not checked (grasp height is visible, friction is not). Knock-over by the arm sweep: checked as timing, s268 upright, s286 tipped. The contact is occluded.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/PickPlaceCounterToCabinet_ep086_fail.mp4

### seed 1094 (ep094)
1. Log: `750 steps; closest to point 3.3 cm (s84), to target 0.0 cm (s332); closes 1: s408 at (0.39,-0.89,1.02) ptr 8.5 tgt 0.2 cm touch n two n L n R n; object height max 1.9 cm at s376, end 0.0 cm; end gripper (0.83,-1.55,0.89) ptr 77.9 tgt 20.0 cm, touching n -> close_miss`
2. Frames: the object is a hot dog in a bun, lying on the counter in front of an espresso machine's drip tray. An open upper-cabinet door hangs in front of it in the right view.
   - s84 to s360 (left and right views): the gripper hovers just above and behind the hot dog, fingers open, almost still, for about 280 steps without closing.
   - s370 to s380: the fingers push down on the hot dog, which rotates and shifts slightly. This matches the log's 1.9 cm height at s376.
   - s390 to s405: the fingers are around or over the hot dog (partly occluded).
   - s408: close.
   - s412 to s429: the hand pulls away empty. The hot dog lies at about its original place, slightly rotated.
   - s450 to s749: the arm rises, then wanders low near the stove.
   - The base is static and there are no render faults.
3. Frames ADD: a long stall (about 280 steps hovering with the gripper open) before a single late close, and a nudge of the object just before the close. Consistent with the log (no contact at the close).
4. First wrong step: s84. The hand arrives, then stalls without closing until s408.
5. Label: **close_miss**, same as the log.
6. Cause: stall then misplaced close. The stall is checked (s84 to s360 frames). The exact finger placement at s408 is partly occluded: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/PickPlaceCounterToCabinet_ep094_fail.mp4

---

## TurnOnMicrowave (all with the microwave above the range; the gripper is closed from about s8 to s32 onward, which is normal for pressing)

### seed 1000 (ep000)
1. Log: `450 steps; closest to point 12.0 cm (s199), to target 8.8 cm (s199); closes 1: s8 ... ptr 26.9 tgt 20.0 cm touch n; fixture joint move max 0.000; end gripper (3.83,-1.48,1.03) ptr 106.9 tgt 20.0 cm, touching n -> no_approach`
2. Frames (right view, 1.4x):
   - s16 to s56: the hand rises to the microwave's lower front.
   - s150 to s234: the gripper points UP, with its fingertips at the lower left of the button panel. It drifts slowly but never pushes into the panel.
   - s250 to s449: the arm drops to the cooktop and then low in front of the stove. The last 30 steps are quiet.
   - The base is static and there are no render faults.
3. Frames ADD: the hand did get to within about one hand length of the panel bottom, pointing up rather than toward the panel. The log's no_approach is borderline (12 cm).
4. First wrong step: s150 to s200, a hover below the panel with the wrong orientation.
5. Label: **no_approach**, same as the log, borderline.
6. Cause: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/TurnOnMicrowave_ep000_fail.mp4

### seed 1017 (ep017)
1. Log: `450 steps; closest to point 21.2 cm (s40), to target 16.6 cm (s39); closes 1: s24 ... ptr 23.9 tgt 19.2 cm touch n; fixture joint move max 0.000; end gripper (2.08,-1.65,0.86) ptr 146.0 tgt 20.0 cm, touching n -> no_approach`
2. Frames:
   - s10 to s45: the hand rises to the bottom edge of a built-in microwave, below and left of its panel.
   - s50 onward: it drops to cabinet-door level.
   - s100 to s275: it hangs around the lower cabinet handles.
   - s300 to s449: the arm stays folded low. The last 30 steps are quiet.
   - The base is static and there are no render faults.
3. Frames ADD: nothing against the log. The hand never comes near the panel.
4. First wrong step: s45 to s50, turning back down.
5. Label: **no_approach**, same as the log.
6. Cause: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/TurnOnMicrowave_ep017_fail.mp4

### seed 1053 (ep053)
1. Log: `450 steps; closest to point 35.3 cm (s15), to target 20.0 cm (s0); closes 1: s20 ... ptr 36.5 tgt 20.0 cm touch n; fixture joint move max 0.000; end gripper (3.49,-1.39,1.07) ptr 138.2 tgt 20.0 cm, touching n -> no_approach`
2. Frames:
   - s5 to s45: the hand hovers over the cooktop, well below the microwave.
   - s50 to s175: it drops in front of the stove.
   - s200 to s449: the arm stays low at the oven front. The last 30 steps are quiet.
   - The base is static and there are no render faults.
3. Frames ADD: the hand acts on the stove area, not the microwave. Consistent with the log.
4. First wrong step: s15.
5. Label: **no_approach**, same as the log.
6. Cause: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/TurnOnMicrowave_ep053_fail.mp4

### seed 1076 (ep076)
1. Log: `450 steps; closest to point 24.1 cm (s47), to target 20.0 cm (s0); closes 1: s22 ... ptr 33.4 tgt 20.0 cm touch n; fixture joint move max 0.000; end gripper (1.58,-2.12,0.90) ptr 146.5 tgt 20.0 cm, touching n -> no_approach`
2. Frames:
   - s20 to s60: the hand is over the grates of a gas cooktop, pointing forward, about 30 cm below the microwave panel.
   - s70 to s130: it descends toward the stove front.
   - s175 to s449: the arm lies low across the stove front. The last 30 steps are quiet.
   - The base is static and there are no render faults.
3. Frames ADD: the same stove-level hover as ep053. Consistent with the log.
4. First wrong step: s47 to s60.
5. Label: **no_approach**, same as the log.
6. Cause: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/TurnOnMicrowave_ep076_fail.mp4

### seed 1081 (ep081)
1. Log: `450 steps; closest to point 4.0 cm (s125), to target 0.8 cm (s125); closes 1: s32 ... ptr 26.9 tgt 20.0 cm touch n; fixture joint move max 0.000; end gripper (3.12,-2.30,1.02) ptr 104.9 tgt 20.0 cm, touching n -> approach_no_close`
2. Frames (right view, 1.8x):
   - s90 to s132: the arm reaches up in front of the microwave, gripper pointing UP. The fingertips sit at the lower front of the microwave, just under the button panel, and hold there for about 40 steps. No forward push is visible.
   - s138 to s156: the hand drops to stove level.
   - s162 to s449: the arm stays low (the left view never shows the gripper). The last 30 steps show the arm moving low.
   - The base is static and there are no render faults.
3. Frames ADD: the hand reached the panel area, but with the fingers pointing up and no press motion. The log has 4.0 cm with no contact, so frames and log agree.
4. First wrong step: s125 to s138. It is at the panel and then leaves without pressing.
5. Label: **approach_no_close**, same as the log. For a button this means "reached, did not press".
6. Cause: orientation and no press motion. Checked as observed (s90 to s132). Why it left: not checked.
7. Video: /Users/aditya/apollo-lab/runs/eval_media/fr20_t1b/TurnOnMicrowave_ep081_fail.mp4

---

## Counts by label (after all 15 were labelled)

| task | no_approach | approach_no_close | close_miss | grasp_no_lift | touch_no_actuate | other |
|---|---|---|---|---|---|---|
| OpenDrawer | 0 | 0 | 5 (2 borderline) | 0 | 0 | 0 |
| PickPlaceCounterToCabinet | 1 | 0 | 2 | 2 | 0 | 0 |
| TurnOnMicrowave | 4 (1 borderline) | 1 | 0 | 0 | 0 | 0 |

Against the log labels, 5 of 15 changed. All 5 are OpenDrawer:
- 3 changed from touch_no_actuate to close_miss (ep005, ep050, ep075).
- 2 changed from no_approach to close_miss, both borderline (ep013, ep033).

## Main patterns
- **OpenDrawer, 5 of 5:** the gripper comes at the handle from below, pointing straight up, and puts its fingertips at one end of the handle. It closes beside or under the bar, nothing moves, and the hand drops away. It then wanders, often far to one side, for the remaining 500+ steps. There is no second real attempt in any episode.
- **PickPlace:**
  - 2 grasps were taken too high (jar cap in ep027, top of cup in ep086), and the object slipped out on the lift.
  - 2 closes were offset or late (ep037 sideways offset; ep094 a 280-step hover, then a late close).
  - 1 episode never approached (ep029).
  - Side effects: the arm knocked the cup over at about s285 in ep086, and the hand poked into the toaster oven for about 300 steps in ep027.
- **Microwave:**
  - 3 of 5 stay at cooktop or cabinet level and never rise to the over-the-range microwave panel (ep017, ep053, ep076).
  - 2 of 5 reach the panel's lower edge but with the fingers pointing up and no forward press (ep000 at 12 cm, ep081 at 4 cm).

## Contradictions with the log
1. **touch_no_actuate is mislabelled** in OpenDrawer ep005, ep050 and ep075. The log's own contact flags are n at every step, and the frames show no contact. The automatic rule seems to treat "tgt 0.0" as touch. For fixtures, tgt is the distance to the whole drawer body box, so 0.0 means "in front of the drawer face", not contact. This is likely a bug in the auto-labeller.
2. **no_approach is too strict** in OpenDrawer ep013 and ep033. The close happens 6.6 to 7.4 cm from the drawer box at the handle end, which looks like a near miss in the frames. ptr is large (16 to 19 cm) because the point is at the other end of the handle.
3. **The log cannot show** the cup knock-over timing in ep086 (s285, by the arm), the 280-step stall in ep094, or the up-pointing gripper orientation behind all the drawer failures. No log number contradicts these; they are additions.

## Pipeline checks done
- Frame count equals the step count in all 15 videos (750 for drawer and pick-place, 450 for microwave).
- No identical consecutive frames in any video (pixel difference computed over the full video). No garbled or corrupt frames in any frame I viewed.
- Both views are external shoulder cameras. The scene background is static from s0 to the end in every episode, so the base did not move.
- The scene matches the task in every episode: a drawer with a handle; an object on the counter with an open cabinet; a microwave above the range.
- No command point or marker is drawn in the videos. I could not check from the frames that the commanded 3D point lies on the right part. I inferred the target from the task, scene and log positions. For PickPlace ep029 the target object (probably the glass) is not confirmed.
- Not checked: gripper penetration into the toaster oven (PickPlace ep027, late phase); the source of the 0.012 drawer joint motion (OpenDrawer ep075).

Frames, crops and contact sheets: ~/apollo-lab/runs/eval_media/fr20_frames/t1b/ (ov_*, *_c*, *_z*, last_*.png).

---

# Frame review, run T2c (pp6_3d, 3D point command, scripted pick then place)

Reviewer: frame pass, Dec 20 2026. Rules followed: docs/video_review_rules.md. No other labels or notes read.

## Setup and method
- Episodes: all 15 failures given in the state log (fixed list, no browsing): PickPlaceCounterToCabinet seeds 1001, 1002, 1006, 1007, 1012, 1025, 1029, 1034; PickPlaceSinkToCounter seeds 1008, 1013, 1015, 1020, 1030, 1041, 1043.
- Video layout, worked out from frames: 512x256 = two third-person cameras side by side, both mounted on the robot (left half = left-shoulder view, right half = right-shoulder view). No wrist camera. One frame per step: frame counts 750 (Cabinet) and 900 (Sink) match the log step counts.
- Frames pulled per episode: overview every 30 steps (s0 to the last step, 26-31 frames); a 3x crop-and-upscale sheet of both cameras at 16-20 steps with stride 1-3 around the closest approach and at every logged close; the last 30 steps (every 10, or every 5-6 for some). 45-55 frames per episode. Images: ~/apollo-lab/runs/eval_media/fr20_frames/t2c/ (ov_* overview, cr_* crops, late_cc001, tails.png).
- Also read the per-episode state npz next to each video (same source as the log) to check what "ptr" means.

## What the "ptr 8-16 cm with tgt 0" pattern is (checked)
- In all 15 npz files the commanded point (tpos) equals the object position (opos) at s0 to under 1 mm and never changes. The commanded point is the object's centre (origin) at the start. It is on the object by construction. The video draws no marker, so the frames cannot show the point itself.
- ptr = |gripper site - commanded point| (dist_center in the npz, matches the log values).
- When the log shows tgt 0 with ptr 8-17 cm, the frames show the fingertips against the side or end of the object, with the hand off to one side (1002, 1025, 1030, 1041, 1020), or the hand pushing a tall object over (1007). Contact data agrees: in every touching episode only one finger ever touches (two = 0 at every step in all 15 episodes). For the tall objects (1007 box, 1025 grater), part of the ptr is the object's height: the centre sits 6-10 cm above the counter.
- So ptr itself is correct, and the point is not off the object. The label rule goes wrong in another place: "touch" (any one finger) plus no lift gives grasp_no_lift. No episode had a grasp. All six grasp_no_lift labels from the log become close_miss or other below.

---

## PickPlaceCounterToCabinet

### seed 1001
(1) Log: `seed 1001: 750 steps; closest to point 9.0 cm (s79), to target 1.2 cm (s81); closes 7: s78 at (5.49,-1.77,0.94) ptr 9.0 tgt 1.7 cm touch n two n L n R n; s589 at (4.40,-1.18,1.08) ptr 122.6 tgt 20.0 cm touch n two n L n R n; s595 at (4.39,-1.19,1.07) ptr 123.1 tgt 20.0 cm touch n two n L n R n; s600 at (4.37,-1.21,1.06) ptr 123.3 tgt 20.0 cm touch n two n L n R n; s611 at (4.42,-1.16,1.03) ptr 120.4 tgt 20.0 cm touch n two n L n R n; s621 at (4.48,-1.10,1.09) ptr 118.8 tgt 20.0 cm touch n two n L n R n (+1 more); object height max -0.0 cm at s0, end -0.0 cm; end gripper (4.43,-1.21,0.73) ptr 119.4 tgt 20.0 cm, touching n -> close_miss`

(2) Scene: grey kitchen. A pump soap dispenser, a small yellow item and a black ladle stand on the counter left of a sink. A blue bottle is on the open cabinet's shelf. From s30 to s60 the arm reaches down to the dispenser/ladle group. From s62 to s96 (crop cr_cc001_a) the hand lies horizontal at counter height, fingers pointing left. It ends at the base of the dispenser, just right of the ladle's bowl. The close at s78 happens there. The fingers look the same before and after the close in both views, and no object moves: dispenser, yellow item and ladle sit in the same pixels from s62 to s96 and again at s100 and s130. From s100 to s210 the arm swings right over the sink. From about s240 to s749 it is folded down near the robot base, below counter height, with only the forearm in view. The closes at s589-633 happen there, in air, far from everything (late_cc001). The camera views shift a little between s589, s600 and s720 (the counter slides in the image), so the base is moving or turning. No render faults.

(3) Frames ADD: which objects are near the hand; no object moved at any point; the late closes are on air at the robot body. Frames CANNOT settle which object is the target: the target centre is at z 0.944, which fits the flat ladle better than the tall dispenser, but this is inferred, not seen. No contradiction with the log.

(4) First wrong step: s70-78. The approach ends about 9 cm from the target centre, beside the object cluster, and the gripper closes on air at s78.

(5) Label: close_miss (same as the log).

(6) Cause of the off-centre approach: not checked. Base drift: seen in frames, effect on the approach not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceCounterToCabinet_ep001_fail.mp4

### seed 1002
(1) Log: `seed 1002: 750 steps; closest to point 7.6 cm (s100), to target 0.0 cm (s92); closes 1: s94 at (0.79,-0.36,0.93) ptr 7.9 tgt 0.0 cm touch Y two n L Y R n; object height max 0.0 cm at s91, end 0.0 cm; end gripper (0.60,-1.18,0.95) ptr 90.4 tgt 20.0 cm, touching n -> grasp_no_lift`

(2) Target: a small brown object (pine-cone-like) on a dark counter, under the corner of an open upper-cabinet door, next to a yellow ball. Distractors: a knife block and lettuce on the cabinet shelf. The arm comes in low with the hand horizontal and the fingers pointing forward-left (s60-s90). In the left view (cr_cc002_a, s76-s102) the hand body hides the object. In the right view the white fingertips sit against the near side of the brown object, just under the cabinet door's lower corner (s88-s102). The close at s94 changes nothing visible: the object does not rise, and the yellow ball beside it does not move. By the log the object tilts 6.75 deg at s98 and moves 0.8 cm in xy. The gripper never reopens after s94. At s106-s124 the arm pulls back with the gripper closed, and the object stays in place (visible again at s116 and s124). From s150 to s749 the arm folds low near the base and moves about there (s450-s690 it lifts a little and drops again). It never returns to the object. The last frames show the object and ball where they started.

(3) Frames ADD: a side approach with horizontal fingers; the object sits close under the door corner; the arm leaves at s106 with the gripper still closed and the pick command still active. CONTRADICT the log label: the log says grasp_no_lift. Contact is one finger (L) only, and the frames show the fingertips against one side, not around the object. This is a one-finger nudge, not a grasp. The finger placement at the close is hidden in the left view and only partly visible in the right.

(4) First wrong step: s92, first contact with one finger from the side, then the close at s94 with the object outside the finger gap (inferred from the contact data plus the right view).

(5) Label: close_miss (log: grasp_no_lift; changed because no two-finger contact and no grasp is visible).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceCounterToCabinet_ep002_fail.mp4

### seed 1006
(1) Log: `seed 1006: 750 steps; closest to point 16.1 cm (s94), to target 9.0 cm (s93); closes 4: s87 at (3.95,-1.96,0.93) ptr 16.4 tgt 9.1 cm touch n two n L n R n; s89 at (3.95,-1.96,0.93) ptr 16.3 tgt 9.0 cm touch n two n L n R n; s600 at (2.97,-1.38,1.00) ptr 130.7 tgt 20.0 cm touch n two n L n R n; s608 at (2.91,-1.43,1.06) ptr 133.5 tgt 20.0 cm touch n two n L n R n; object height max 0.0 cm at s552, end -0.0 cm; end gripper (2.88,-1.47,1.11) ptr 135.7 tgt 20.0 cm, touching n -> no_approach`

(2) Scene: stove at left, toaster on the counter corner. A small red object and a small brownish glass item sit at the counter edge left of the toaster (s0). The hand comes in horizontally over the stove edge (s66-s100, cr_cc006_a). It stops with the fingertips a short gap left of the red object; in the right view a clear strip of counter shows between the fingertips and the red item (s84-s96). Closes at s87 and s89 happen there in air. Nothing moves. The hand pulls back at s106-s124 and folds near the base from about s240. It stays there to s749. The late closes at s600 and s608 are in air near the base. The view shifts slowly over the episode (tails.png, s720-s749): the base is moving.

(3) Frames ADD: the hand did reach the target area and stopped just short (log tgt 9 cm), then closed in air. CONTRADICT the log label: no_approach comes from ptr > 15 cm, but the frames show a real approach that stopped a few centimetres short of the red object. Target identity (red item or the glass item beside it) is not settled by the frames.

(4) First wrong step: s84-s87. The approach stops short and the gripper closes on air.

(5) Label: close_miss (log: no_approach; changed because the hand reached the target area and closed next to it).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceCounterToCabinet_ep006_fail.mp4

### seed 1007
(1) Log: `seed 1007: 750 steps; closest to point 16.3 cm (s59), to target 0.0 cm (s55); closes 2: s78 at (0.46,-0.88,0.98) ptr 16.9 tgt 0.0 cm touch Y two n L n R n; s227 at (0.50,-0.86,1.01) ptr 19.1 tgt 14.4 cm touch n two n L n R n; object height max 0.5 cm at s64, end -6.1 cm; end gripper (1.45,-1.39,0.90) ptr 108.3 tgt 20.0 cm, touching n -> grasp_no_lift`

(2) Target: a tall speckled box (the target centre is at z 1.054, about 13 cm above the counter) standing left of a coffee machine, with green produce behind it. The hand comes in at counter level between the box and the coffee machine (s44-s52) and presses on the box's right side. From s58 to s84 the box leans left with its top tipping (cr_cc007_a). The log shows a 0.55 cm rise at s64 from the tilt, and a close at s78 with one-finger contact. By s90 the box leans hard, and by s100 it lies on its side on the counter, uncovering the green produce. The log shows 115 deg tilt at s100, 19.8 cm xy movement and a 6.3 cm drop. The gripper opens at s124. From s110 to s300 the hand works in front of the coffee machine, where the box used to stand. The close at s227 is there, in air. From s330 to s570 the arm moves about in front of the machine with the gripper closed. From s600 it is folded low near the base. The camera view shifts between s600, s630 and s690: the base is moving.

(3) Frames ADD: the hand pushed the target over sideways; it never grasped it. CONTRADICT the log label: the log says grasp_no_lift, but the object was knocked down, not grasped. "touch Y two n" at s78 is a finger pushing a falling box.

(4) First wrong step: s55, first contact pushing the box's side. The tip is visible from s62.

(5) Label: other (knocked the target over before any grasp) (log: grasp_no_lift).

(6) Cause of the failure: checked. Frames s58-s100 show the hand pushing the box over. Why the hand came in against the side: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceCounterToCabinet_ep007_fail.mp4

### seed 1012
(1) Log: `seed 1012: 750 steps; closest to point 114.2 cm (s0), to target 20.0 cm (s0); closes 2: s103 at (3.96,-0.94,0.94) ptr 124.7 tgt 20.0 cm touch n two n L n R n; s105 at (3.96,-0.94,0.94) ptr 124.7 tgt 20.0 cm touch n two n L n R n; object height max 0.0 cm at s4, end 0.0 cm; end gripper (3.53,-0.99,1.06) ptr 128.1 tgt 20.0 cm, touching n -> no_approach`

(2) Scene: a double sink under an open cabinet; spray and condiment bottles behind the sink. In the npz the target is 1.14 m from the gripper at s0 (the other 14 episodes start 0.31-0.69 m away). No candidate object near the hand stands out in the s0 frames. From s30 to s240 the arm reaches over the left sink basin and the counter edge, then folds. Closes at s103 and s105 are over the sink in air (124.7 cm from the point). From about s330 the camera view turns steadily to the right; by s450-s749 a dark glass or cup appears on the counter right of the bottles (ov_cc012_00/01). The base is rotating. The arm ends raised with the wrist bent (s600-s749) and touches nothing. No object moves.

(3) Frames ADD: the base turns about 30-40 deg during the episode, and a dark glass comes into view on the right. That glass may be the target, but this is not confirmed. The log's "closest to point at s0" fits a target out of reach from the start pose. No contradiction with the log.

(4) First wrong step: s0. The episode starts with the target about 1.1 m away, out of arm reach.

(5) Label: no_approach (same as the log).

(6) Cause: the start distance is checked in the state data (1.14 m at s0). That this is the cause of failure, and whether it is a scene-placement fault, is not checked in frames. Flag for a pipeline check: robot start placement for this seed.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceCounterToCabinet_ep012_fail.mp4

### seed 1025
(1) Log: `seed 1025: 750 steps; closest to point 13.6 cm (s94), to target 0.0 cm (s72); closes 3: s81 at (3.33,-0.43,0.96) ptr 13.9 tgt 0.0 cm touch Y two n L n R n; s632 at (2.67,-1.42,0.97) ptr 129.3 tgt 20.0 cm touch n two n L n R n; s640 at (2.73,-1.48,1.05) ptr 131.5 tgt 20.0 cm touch n two n L n R n; object height max 0.0 cm at s81, end -0.0 cm; end gripper (2.71,-1.45,1.19) ptr 130.5 tgt 20.0 cm, touching n -> grasp_no_lift`

(2) Scene: two bottles (oil, dark sauce), a black toaster, a red-and-silver box grater and a white pitcher on the counter. The target centre at z 1.034 fits the upright grater. The hand comes in horizontally between the toaster and the grater (s60-s90, cr_cc025_a). From s66 to s90 the fingertips sit against the grater's left face. In the right view the fingers touch the grater side; they do not reach around it (the grater is wider than the finger opening). The close at s81 happens with the fingers on that side face. The grater wobbles slightly (log: tilt 1.7 deg at s85, 1.1 cm xy) but does not rise. At s94-s130 the hand pulls back, and the grater stays upright in place. From s240 to s749 the arm is folded near the base (ov_cc025, tails.png). The closes at s632 and s640 are there in air.

(3) Frames ADD: the fingers met the grater's side face; it was never between the fingers. CONTRADICT the log label: the log says grasp_no_lift, the frames show a one-finger side touch.

(4) First wrong step: s72, the fingertips touch the grater's side face; the close at s81 follows.

(5) Label: close_miss (log: grasp_no_lift).

(6) Cause: not checked. The grater's width compared with the finger opening is a likely factor; it is seen in frames but not measured.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceCounterToCabinet_ep025_fail.mp4

### seed 1029
(1) Log: `seed 1029: 750 steps; closest to point 26.5 cm (s81), to target 12.4 cm (s80); closes 6: s71 at (3.27,-0.41,1.01) ptr 26.8 tgt 12.8 cm touch n two n L n R n; s73 at (3.27,-0.41,1.01) ptr 26.8 tgt 12.8 cm touch n two n L n R n; s235 at (3.49,-0.63,1.37) ptr 62.5 tgt 20.0 cm touch n two n L n R n; s246 at (3.51,-0.66,1.42) ptr 67.9 tgt 20.0 cm touch n two n L n R n; s496 at (3.34,-0.32,1.36) ptr 52.1 tgt 20.0 cm touch n two n L n R n; s504 at (3.35,-0.33,1.37) ptr 52.7 tgt 20.0 cm touch n two n L n R n; object height max 0.0 cm at s405, end 0.0 cm; end gripper (2.73,-1.25,1.19) ptr 83.8 tgt 20.0 cm, touching n -> no_approach`

(2) Scene: a blue-grey toaster oven on the counter, a transparent glass standing in front of its left end, a small yellow item right of the oven, and a knife block further right. The hand goes to the oven's front, centre-right, at the door and knob panel (s50-s100, cr_cc029_a). The closes at s71 and s73 happen there in air (12.8 cm from the target body). Nothing moves. The glass at the oven's front-left stays untouched in every frame. From s150 to s300 the hand rises over the oven, and from s300 to s560 it turns its wrist above the oven roof. The closes at s235, s246, s496 and s504 are above the oven in air. From about s600 the arm folds near the base (tails.png). The npz offset at the closest step puts the target about 25 cm along -x from the hand. That fits the glass at the oven's left end (target z 0.994 also fits a standing glass), not the yellow item.

(3) Frames ADD: the hand went to the toaster oven (a neighbour appliance) and stayed around it. CONTRADICT the log label in part: no_approach suggests the hand never went anywhere useful; in fact it went to the wrong thing. The target being the glass is inferred, not seen.

(4) First wrong step: s50-s60, the approach heads to the oven front instead of the glass.

(5) Label: wrong_object (log: no_approach; changed because the hand goes to and works around a neighbour object).

(6) Cause: not checked. The glass is transparent and hard to see in both views (s0 crops); whether that matters is not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceCounterToCabinet_ep029_fail.mp4

### seed 1034
(1) Log: `seed 1034: 750 steps; closest to point 31.9 cm (s75), to target 17.7 cm (s85); closes 2: s86 at (4.81,-0.35,0.93) ptr 32.3 tgt 17.8 cm touch n two n L n R n; s623 at (4.14,-1.44,1.08) ptr 120.1 tgt 20.0 cm touch n two n L n R n; object height max 0.0 cm at s14, end 0.0 cm; end gripper (4.30,-1.57,0.94) ptr 129.3 tgt 20.0 cm, touching n -> no_approach`

(2) Scene: a wine bottle (left) and a round flat pastry or cookie (right) on a dark counter; cups on an upper shelf. The target centre at z 1.048 fits the upright bottle. From s56 to s96 the hand lies horizontal on the bare counter between the bottle and the pastry, nearer the pastry in both views (cr_cc034_a). The close at s86 is on empty counter, about 18 cm from the bottle body. Nothing moves. At s104-s116 the hand lifts and turns; it never goes to the bottle. From about s240 the arm folds low near the base. The closes at s619-s625 are out of view near the base. At s619-s749 the bottle and pastry are unmoved. The view shifts slightly between s619 and s749: the base is moving.

(3) Frames ADD: the hand stopped on empty counter about 30 cm short of the bottle, between the two objects. It touched neither. No contradiction with the log label.

(4) First wrong step: s56-s75, the approach ends on empty counter.

(5) Label: no_approach (same as the log).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceCounterToCabinet_ep034_fail.mp4

---

## PickPlaceSinkToCounter

### seed 1008
(1) Log: `seed 1008: 900 steps; closest to point 11.2 cm (s193), to target 3.0 cm (s187); closes 1: s163 at (0.20,-2.42,0.72) ptr 14.4 tgt 4.8 cm touch n two n L n R n; object height max -0.0 cm at s0, end -0.0 cm; end gripper (1.13,-2.28,0.92) ptr 84.2 tgt 20.0 cm, touching n -> close_miss`

(2) Target: a yellow corn cob lying in the left basin of a double sink. From s120 to s215 the hand points down into the left basin and hovers just in front of and above the corn (cr_sc008_a). A gap shows between the fingertips and the corn in the left view at every step from s140 to s215. The close at s163 is in air. The gripper never reopens. Through s187-s193 (closest: tgt 3 cm) the fingertips stay off the corn, and the corn never moves. From s240 to s300 the arm sweeps low across the basin past the corn with the gripper closed, still without contact. It then folds near the base. At s870-s899 the arm rises over the sink again (tails.png). The corn stays in place to the end.

(3) Frames ADD: the hand hovered beside the corn and closed early, about 5 cm away; then it swept past it with the gripper already shut. No contradiction with the log.

(4) First wrong step: s163, the gripper closes on air beside the corn and never reopens.

(5) Label: close_miss (same as the log).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceSinkToCounter_ep008_fail.mp4

### seed 1013
(1) Log: `seed 1013: 900 steps; closest to point 32.5 cm (s116), to target 20.0 cm (s0); closes 6: s120 at (2.35,-2.20,0.93) ptr 33.7 tgt 20.0 cm touch n two n L n R n; s678 at (2.68,-1.94,0.91) ptr 36.4 tgt 20.0 cm touch n two n L n R n; s686 at (2.67,-1.93,0.90) ptr 36.6 tgt 20.0 cm touch n two n L n R n; s694 at (2.66,-1.93,0.90) ptr 36.8 tgt 20.0 cm touch n two n L n R n; s699 at (2.65,-1.93,0.89) ptr 36.7 tgt 20.0 cm touch n two n L n R n; s706 at (2.64,-1.93,0.89) ptr 36.6 tgt 20.0 cm touch n two n L n R n; object height max 0.0 cm at s290, end 0.0 cm; end gripper (2.52,-1.10,1.02) ptr 119.9 tgt 20.0 cm, touching n -> no_approach`

(2) Target: a small green cucumber in a single sink with a dish rack on its left side. From s60 to s156 the arm reaches over the counter right of the sink, never over the cucumber (cr_sc013_a). The close at s120 is there on the right counter, in air. From s240 to s450 the hand moves about at the right counter edge. From s510 to s720 it comes back to the front-left rim of the sink near the dish rack. The closes at s678-s706 happen there at rim height (z 0.89-0.91), above the sink and about 36 cm from the cucumber. The hand never goes down into the basin. The cucumber never moves. From s750 the arm folds near the base.

(3) Frames ADD: two separate wrong places (the right counter, then the front-left rim); neither is over the target. No contradiction with the log.

(4) First wrong step: s60-s100, the approach goes to the counter right of the sink.

(5) Label: no_approach (same as the log).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceSinkToCounter_ep013_fail.mp4

### seed 1015
(1) Log: `seed 1015: 900 steps; closest to point 15.2 cm (s196), to target 9.7 cm (s203); closes 5: s211 at (2.06,-0.36,0.90) ptr 15.2 tgt 9.7 cm touch n two n L n R n; s283 at (1.98,-0.80,1.18) ptr 66.4 tgt 20.0 cm touch n two n L n R n; s291 at (1.98,-0.84,1.19) ptr 70.7 tgt 20.0 cm touch n two n L n R n; s435 at (2.02,-0.93,1.06) ptr 72.2 tgt 20.0 cm touch n two n L n R n; s441 at (1.99,-0.93,1.07) ptr 72.4 tgt 20.0 cm touch n two n L n R n; object height max 0.0 cm at s0, end -0.1 cm; end gripper (2.42,-1.53,1.00) ptr 135.4 tgt 20.0 cm, touching n -> no_approach`

(2) Target: a small red item next to the drain in the right basin of a double sink. Its 28 deg tilt at s23 happens while the hand is still high above (s20 frame), so that is the object settling at the start, not the robot. From s150 to s220 the hand hangs straight above the red item, fingers down (cr_sc015_a). In the right view the fingertips seem to reach the item, but the log puts the gripper at z 0.90 against the object's 0.79, so the hand is about 10 cm above it and the overlap is perspective. The close at s211 is in air above the item. The hand never goes lower. From s240 to s291 it pulls back toward the robot; the closes at s283 and s291 are in air at the counter front. The closes at s435 and s441 are low near the base. From s480 to s600 the arm moves about over the counter's front edge and right counter, then folds (tails.png). The red item stays in place.

(3) Frames ADD: the hand did approach and hover straight over the target; it stopped about 10 cm high and closed there. CONTRADICT the log label: no_approach (ptr 15 cm) understates it; the approach is correct in xy and fails only in height.

(4) First wrong step: s196-s211. The descent stops about 10 cm above the object, then the gripper closes in air.

(5) Label: close_miss (log: no_approach).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceSinkToCounter_ep015_fail.mp4

### seed 1020
(1) Log: `seed 1020: 900 steps; closest to point 5.7 cm (s430), to target 0.0 cm (s429); closes 3: s165 at (0.26,-1.97,0.72) ptr 11.0 tgt 6.4 cm touch n two n L n R n; s439 at (0.34,-1.92,0.74) ptr 6.4 tgt 0.0 cm touch Y two n L n R Y; s444 at (0.33,-1.92,0.74) ptr 7.0 tgt 0.0 cm touch Y two n L n R Y; object height max 0.7 cm at s451, end 0.0 cm; end gripper (0.59,-1.94,0.93) ptr 30.1 tgt 20.0 cm, touching n -> grasp_no_lift`

(2) Target: a small orange item at the drain of the right basin of a double sink. First visit, s120-s240: the hand hovers above the basin, and the close at s165 is in air (6.4 cm from the item); the gripper opens at s272. Second visit, s390-s480 (cr_sc020_a): the hand comes down at the drain. From s426 to s462, in the right view, the fingertips sit on the item. Contact is the right finger only, from s429 to s450. The closes at s439 and s444 come with the item squeezed out sideways. Through s441-s456 the item's shape on screen changes as it tips (log: 49 deg tilt and a 0.7 cm rise at s451). It does not come up with the hand. By s480 the hand rises without it, and at s524 the item lies back at the drain. The left view hides the fingers behind the upper arm from s400 to s462. Later the arm moves about at the sink front and right counter. At s870-s899 the hand is at the counter's right edge (tails.png).

(3) Frames ADD: two attempts; the second presses one fingertip on the item and tips it. CONTRADICT the log label: grasp_no_lift. The 0.7 cm rise is from tipping, not from a grasp: one finger only, and the item stays at the drain as the hand rises.

(4) First wrong step: s165, the first close on air. On the real attempt, s429: one finger lands on the item instead of the item lying between the fingers.

(5) Label: close_miss (log: grasp_no_lift).

(6) Cause: not checked. Finger placement is partly seen in the right view only.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceSinkToCounter_ep020_fail.mp4

### seed 1030
(1) Log: `seed 1030: 900 steps; closest to point 8.3 cm (s180), to target 0.0 cm (s158); closes 3: s167 at (0.31,-2.41,0.73) ptr 8.8 tgt 0.0 cm touch Y two n L n R n; s169 at (0.31,-2.41,0.73) ptr 8.7 tgt 0.0 cm touch Y two n L n R n; s266 at (0.56,-2.27,1.12) ptr 49.6 tgt 20.0 cm touch n two n L n R n; object height max 0.0 cm at s176, end 0.0 cm; end gripper (1.10,-2.82,1.45) ptr 109.3 tgt 20.0 cm, touching n -> grasp_no_lift`

(2) Target: a dark green cylinder in the left basin, lying next to a second green piece. It may be one object in two parts or two objects; the frames do not settle this. From s140 to s200 the hand comes into the basin horizontally, fingers pointing left, at the right end of the green items (cr_sc030_a). The fingertips press against that end; the fingers are not around the item. Contact runs from s158 to s173, one finger only. The closes at s167 and s169 come while the hand is end-on. From s172 to s186 the green items shift and turn (log: 22 deg tilt at s176, 3.3 cm xy movement). They stay on the basin floor. The gripper opens at s260. From s230 to s280 the hand rises to the right basin rim, and the close at s266 is there in air. From s300 the arm moves about low at the counter front, and at s870-s899 it reaches over the counter at left (tails.png). The target stays in the left basin.

(3) Frames ADD: an end-on, horizontal approach that pushes the target along the basin floor. CONTRADICT the log label: grasp_no_lift. There was no grasp, only a one-finger push.

(4) First wrong step: s158, the fingertips meet the item's end; the close follows at s167.

(5) Label: close_miss (log: grasp_no_lift).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceSinkToCounter_ep030_fail.mp4

### seed 1041
(1) Log: `seed 1041: 900 steps; closest to point 9.0 cm (s159), to target 0.0 cm (s150); closes 2: s155 at (0.32,-2.07,0.76) ptr 9.4 tgt 0.0 cm touch Y two n L Y R n; s405 at (0.36,-2.07,0.73) ptr 11.7 tgt 1.7 cm touch n two n L n R n; object height max 0.3 cm at s160, end 0.0 cm; end gripper (0.47,-1.84,0.94) ptr 33.4 tgt 20.0 cm, touching n -> grasp_no_lift`

(2) Target: a green cucumber-like item lying at a slant across the drain of the right basin. From s140 to s170 the hand comes straight down (cr_sc041_a). In the right view the fingertips land on the item's near-left end, not on either side of it. Contact runs from s150 to s160, left finger only. The close at s155 comes with one finger on the end. The item rocks slightly (log: 24 deg tilt at s161, 0.3 cm rise) and stays at the drain. At s190 the hand rises without it. The gripper opens at s249. Second visit, s380-s410: the hand comes in low and horizontally at the basin floor, right of the item. The close at s405 is in air, 1.7 cm from it. The item does not move. The hand leaves by s491. At s870-s899 the arm is at the counter's front-right corner (tails.png).

(3) Frames ADD: the fingertip lands on the end of a slanted object; a second, side-on try closes beside it. CONTRADICT the log label: grasp_no_lift. There was no grasp: one finger only, and the item did not go up with the hand.

(4) First wrong step: s150, one fingertip on the item's end; the close follows at s155.

(5) Label: close_miss (log: grasp_no_lift).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceSinkToCounter_ep041_fail.mp4

### seed 1043
(1) Log: `seed 1043: 900 steps; closest to point 9.0 cm (s182), to target 2.5 cm (s178); closes 3: s166 at (3.15,-2.29,0.76) ptr 11.1 tgt 3.7 cm touch n two n L n R n; s368 at (2.89,-2.20,0.92) ptr 35.7 tgt 20.0 cm touch n two n L n R n; s872 at (3.22,-1.60,0.95) ptr 63.3 tgt 20.0 cm touch n two n L n R n; object height max -0.0 cm at s0, end -0.1 cm; end gripper (3.21,-1.58,1.03) ptr 67.8 tgt 20.0 cm, touching n -> close_miss`

(2) Target: a very small orange-green item next to the drain of a single sink. From s150 to s196 the hand hangs fingers-down over the drain (cr_sc043_a). In the right view a clear gap shows between the fingertips and the item at every step from s160 to s186. The close at s166 is in air. The npz offset at the closest step is 4.5 cm and 7.9 cm horizontally, so the hand is beside the item as well as above it. The gripper opens at s240. At s220-s240 the hand swings out of the basin. The close at s368 is at the sink's right rim in air. The close at s872 is near the base, and the end frames show the arm low at the counter front (tails.png). The item never moves, apart from a start-up settle (8.6 deg tilt at s9, with the hand far away).

(3) Frames ADD: the hand hovered over the drain area next to the item and closed early, in air. No contradiction with the log.

(4) First wrong step: s166, the gripper closes on air.

(5) Label: close_miss (same as the log).

(6) Cause: not checked.

(7) /Users/aditya/apollo-lab/runs/eval_media/fr20_t2c/PickPlaceSinkToCounter_ep043_fail.mp4

---

## Counts by label (frames; all 15 labelled before counting)

| label | Cabinet (8) | Sink (7) | total |
|---|---|---|---|
| close_miss | 4 (1001, 1002, 1006, 1025) | 6 (1008, 1015, 1020, 1030, 1041, 1043) | 10 |
| no_approach | 2 (1012, 1034) | 1 (1013) | 3 |
| wrong_object | 1 (1029) | 0 | 1 |
| other (knocked over) | 1 (1007) | 0 | 1 |
| grasp_no_lift, lift_lost, held_not_placed, approach_no_close, touch_no_actuate | 0 | 0 | 0 |

Log labels for the same episodes: grasp_no_lift 6, no_approach 6, close_miss 3. Changes: all 6 grasp_no_lift become close_miss (5) or other (1, seed 1007). Of the 6 no_approach, 3 stay (1012, 1034, 1013), 2 become close_miss (1006, 1015; the hand reached the target area and closed short or high) and 1 becomes wrong_object (1029). The 3 close_miss labels stay.

Main pattern: no episode reached a grasp. In 15 of 15, two-finger contact never happened (two = 0 at every step). In 9 the hand reached the target area. It then closed on air next to or above the object (1001, 1006, 1008, 1015, 1043), or with one fingertip on the object's side or end (1002, 1020, 1025, 1030, 1041). In one it knocked the target over (1007). The pick command never handed over to place in any episode, so "rarely lifts" really means "never gets the object between the fingers". After the failed close the policy pulls back and wanders or folds near the base for hundreds of steps, often closing in air again. The only retries are the second visits in 1020 and 1041, and both failed the same way.

## Pipeline checks done
- Commanded point: tpos == opos at s0 in all 15 npz files (under 1 mm) and constant after; the point is the object's centre. No marker is drawn in the video, so the point cannot be checked visually.
- Label rule: ptr is correct (= dist_center). The rule maps one-finger "touch" without lift to grasp_no_lift. In this run that label was wrong 6 of 6 times. Suggest requiring two-finger contact (two = Y) for grasp_no_lift, and using tgt (not ptr) to tell no_approach from close_miss. The ptr threshold mislabels approaches to tall objects and approaches that stop high or short (1006, 1015).
- Frames: frame counts equal step counts (750 / 900). No frozen, repeated or garbled frames in any sheet. Both cameras are present and the scene stays the same within each episode. No wrist camera in these videos.
- Seed 1012: the target is 1.14 m from the gripper at s0, against 0.31-0.69 m in the other 14. Possible start-placement fault, not checked further.
- Base motion: the camera views shift during episodes 1001, 1006, 1007, 1012 (large turn from s330), 1034 and others. The policy's base actions move the robot. The effect on the failures is not checked.
- Objects settling at the start (1015 s23, 1043 s9) give tilt values with no robot contact; they are not robot events.
- Finger placement at the close is hidden by the arm in one view for 1002, 1020 and 1030. In those, the right view and the contact data decide the label.

---

## Blind comparison (research labels, file 415)

- Primary labels agree on 35 of 45. 7 differ only at a category boundary (same events seen; mostly close_miss here vs
  short-of-target there, for closes 7-16 cm from the target centre): T1b drawer 005/013/033, T1b pick-place 094,
  T2c cabinet 006, T2c sink 015, T3b 017. 3 differ on fact (where the hand went), for Adi to watch:
  T1b PickPlaceCounterToCabinet ep029 (here no_approach, research wrong-target), T1b TurnOnMicrowave ep053 (here
  no_approach, research wrong-target, low confidence), T2c PickPlaceCounterToCabinet ep029 (here wrong_object;
  research accepts it).
- Found only by research: empty-hand wandering after the miss in 13 of 15 T2c episodes; T1b OpenDrawer ep075 drawer
  joint moved 1.2 cm with no logged contact (possible contact-logging gap; not checked).
- Agreed: T3b ep001 is a correct failure under referent-clean (the hand moved A).
- Next review, set before labelling: close_miss if the close is within 10 cm of the target's surface, else
  no_approach, with the distance printed.
