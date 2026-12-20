# How to review episode videos (Adi, Dec 20 2026)

Videos have too often been reviewed poorly: a glance at 6-8 thumbnails, then a one-line "arm reaches, no fault".
Every agent that reviews robot videos in this project follows these rules.

## Before looking
1. Read the state log first, if there is one, and write one line per episode from it: closest gripper distance to
   the commanded (pointed) object and to the original object, step and gripper position of each close, contact
   (any finger, both fingers), object height over time, where the gripper is at the end. Write these down before
   opening any frame, so the frames test the log and do not just illustrate it.
2. Choose episodes by a fixed rule written down first (seed list or seeded random draw), never by browsing.
3. Do not read anyone else's labels for the same episodes before writing your own.

## Looking
4. Pull many frames, not a handful. Go through the whole episode every 2-5 steps, then frame by frame (stride 1)
   around the approach, every gripper close, lift, hand-over, release and the last 30 steps. Look at every camera
   in the video (left, right, wrist), not just one.
5. Analyse every frame, aggressively. For each frame, state what the gripper, fingers, target object, other objects
   and fixture are doing. Look for: which object the hand goes to; whether the fingers straddle the object or close
   on air, on the side or on a neighbour; whether the object moves at the close; slips; collisions; the arm
   stalling, oscillating or wandering; the base moving; anything off in the render (wrong object, missing object,
   corrupt image, wrong camera).
6. Zoom: crop and upscale the region around the gripper at each close. Small things decide grasps.
7. Compare the frames with the log line. Write what the frames ADD (things the log cannot see) and what they
   CONTRADICT (log says contact, frames show air; log says lifted, frames show tipped). A contradiction is a finding,
   and may be a bug in the log.
8. Name the first step where the episode goes wrong, and tie every claim to a state-log step number.
9. Check the pipeline in the frames: the marker or point is on the right object, no frozen, garbled or repeated
   frames, the right scene and camera.
10. Never describe a failure as "no fault seen" without saying what was checked in which frames.

## Writing it up
11. One line per episode from the log, then one paragraph per episode from the frames, with frame indices.
12. Counts by category only after every episode is labelled. Causes are "checked" only when a frame or a test shows
    them; otherwise "not checked".
13. Give the video path for every episode, so anyone can re-watch it.
14. Reruns that do not fail again are counted apart from the failures, never mixed in.

See also ~/apollo-lab/runs/failure_notes/NOTES.md (same rule, research agent's copy).
