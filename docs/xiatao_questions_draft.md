# Draft for Adi: lab-facts questions for Xiatao (NOT SENT)

Written Sun Nov 29, 2026 from docs/sim_to_real.md sections 4 and 5 and decisions_needed.md item 8.
Adi sends it (or edits it) himself. Nothing here has been sent to anyone.

Why now: the Dec 15 real-arm checklist (sim_to_real.md section 5) has items 2, 3, 5 and 6 (simulated stand-in,
training data, calibration, control bridge) waiting on these answers. Items 4 and 7 are moving without them.

---

Subject: xArm questions for a first real run on Dec 15

Hi Xiatao,

We want a first real-robot run of the policy on Dec 15. To build the simulated stand-in and the control code
this week, I need a few facts about the lab setup. Short answers are fine; "don't know" is fine too.

1. Arm: is it the xArm 7 (or xArm 6, Lite 6, other)? Which controller firmware, and can we stream Cartesian
   position or velocity commands at 20 Hz or faster (servo mode)?
2. Gripper: which one (xArm gripper, Robotiq 2F-85, other), and how do we read its opening?
3. Base: fixed table mount or a mobile base? If fixed, the table height relative to the arm base.
4. Cameras: which depth cameras does the lab have (D435, D455, D405, ZED 2i, other) and how many? Can we
   mount one on the wrist and one fixed looking at the work area? Rough distance from camera to objects?
5. Calibration: is there a hand-eye calibration routine and a checkerboard or AprilTag board we can use?
6. Compute: which GPU machine sits next to the arm, and how is it connected to the controller (same switch,
   direct cable)?
7. Latency: has anyone measured the delay from command to motion on this arm?
8. Scene: can we use a real drawer, cabinet or microwave, or should we plan for a tabletop proxy
   (pick and place, open a drawer box)?
9. Safety: workspace and speed limits you want, and who must be in the room when it runs. Is someone around
   over the break?
10. Timeline: do you see a real-robot result in this paper, or as a follow-up?

What we have on our side: the policy takes two camera images, a 16-number arm state and a command, and
outputs end-effector deltas at 20 Hz. In simulation, our 3D point-map policies are sensitive to depth
quality (they fail when trained on clean depth and tested on D435-like depth, and the reverse), so the
camera model and its mounting matter most for us. A policy trained on mixed depth quality is training now.

Thanks,
Adi

---

Notes for Adi (not part of the message):
- Questions 1, 3 and 4 unblock the most. If he answers only those, the stand-in (item 2) and the
  scripted demos (item 3) can start.
- If the answer to 3 is "fixed table", the fallback in sim_to_real.md section 5 (fixed-base tabletop
  scene) becomes the plan, not the fallback.
- Point 10 is a question about the paper's claim; his answer goes in decisions_needed.md item 4.
