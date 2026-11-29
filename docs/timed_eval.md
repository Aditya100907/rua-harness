# Timed evaluation: tasks completed per minute

Written Sun Nov 29 2026 (standing orders, "More avenues" item 3). Success rate alone hides that an agent which
thinks for 4 minutes per job and a policy that acts in 12 seconds are different products. This file defines
timed metrics, computes them from runs we already have, and adds one clean timing probe.

Script: `scripts/timed_metrics.py` (`extract` reads HexaShell records into a results CSV; `summary` builds the table
below, `results/timed_metrics.md` and `paper/tables/timed.tex`). Probe: `scripts/timed_probe.py`,
`policy/slurm/timed_probe.sh`.

## Definitions

Per episode (control runs at 20 Hz):

| term | meaning | source |
|---|---|---|
| robot s | time the arm and base move: steps / 20. A real robot pays this in full. | `steps` (policy/eval.py), `robot_seconds` (commander), `result.json` `step` (HexaShell) |
| LLM s | time waiting for model replies | `llm_seconds` (commander), sum of `request` seconds in `events.jsonl` (HexaShell) |
| policy s (run) | policy compute as measured in the run | `model_seconds` (policy/eval.py), `run_skill` `model_s` (HexaShell); not logged by the commander |
| policy s (clean est.) | chunks x clean seconds per chunk; chunks = policy steps / 8 | `--chunk-s`, from uncontended runs (below) |
| perception s | SAM 3 calls (HexaShell) or the pointing model (probe) | `sam3` events; probe `pointer_s` |
| real s (est.) | robot s + LLM s + policy s (clean) + perception s: what one episode would take on a real robot with the same agent and policy, if the robot waits for every chunk and every reply | computed |
| sim wall s | measured wall time in the simulator (scene build excluded where separable) | `seconds` |
| sim overhead s | sim wall - LLM - policy (run) - perception: physics, rendering, sandbox. A real robot replaces it by robot s | computed |
| robot s to success | mean robot s over successful episodes | computed |

Throughput: run episodes back to back, failures counted at their full time. Successes per minute = total successes /
total minutes. Tasks in 10 min = 10 x that rate (the renewal-reward expectation; 95% interval by bootstrap over
episodes, 1000 resamples). Reported on three clocks: robot (only motion costs time), real (estimated), sim wall
(as measured).

Why the real clock and not sim wall. Most of our policy and commander rows ran 12 to 24 episode processes on one
node (OMP 2 threads each). Their wall seconds are 4 to 7 times the robot seconds, mostly rendering and contention,
and their policy compute is 0.36 to 0.51 s per 8-step chunk (policy/eval.py, sentence) and 1.0 s (Diffusion Policy).
The same DEM checkpoint on a CPU in HexaShell runs, one episode per job, takes 0.124 to 0.151 s per chunk (v2 0.134,
v3 0.126, v4 0.124, policy alone 0.151; 3,785 chunks). So sim wall time measures our cluster packing, not the system.
The table uses 0.13 s per chunk for the clean estimate, to be replaced by the probe's value (next section). A chunk
covers 0.4 s of robot time, so with the next chunk computed while the current one runs the policy term goes to 0;
the table keeps it (robot waits), which is conservative.

## Results (existing runs, --chunk-s 0.13, budget 10 min)

Means per episode, seconds. "tasks / 10 min" columns: expected successes in 10 minutes of back-to-back episodes
[bootstrap 95%].

| system | split, tasks, seeds | success | robot s | LLM s | policy s clean (run) | perception s | real s (est.) | sim wall s | robot s to success | tasks / 10 min, robot clock | tasks / 10 min, real clock (est.) | tasks / 10 min, sim wall | LLM calls, tokens in |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Policy alone (sentence all18 300k) | target, 18 tasks, 50 seeds | 921/1800 (51%) | 23.2 | 0 | 7.6 (29.8) | 0 | 30.8 | 127.4 | 13.4 | 13.2 [12.4, 14.2] | **10.0 [9.4, 10.7]** | 2.4 | 0 |
| Policy alone (sentence all18 300k) | target, 3 smoke, 50 seeds | 165/300 (55%) | 21.7 | 0 | 7.1 (36.3) | 0 | 28.8 | 132.3 | 13.2 | 15.2 [13.1, 17.6] | 11.5 [9.8, 13.3] | 2.5 | 0 |
| Policy alone (sentence 20k), perfect command | target, 3 smoke, 1000-1019 | 27/60 (45%) | 23.9 | 0 | 7.8 (32.6) | 0 | 31.8 | 134.4 | 11.8 | 11.3 [7.5, 16.5] | 8.5 [5.6, 12.4] | 2.0 | 0 |
| Policy alone (p2 20k), perfect points | target, 3 smoke, 1000-1019 | 37/60 (62%) | 19.5 | 0 | 6.4 (22.9) | 0 | 25.9 | 109.0 | 11.2 | 19.0 [13.3, 26.1] | **14.3 [10.0, 19.7]** | 3.4 | 0 |
| Diffusion Policy alone (300k) | target, 18 tasks, 100 seeds | 230/1800 (13%) | 30.7 | 0 | 10.0 (73.5) | 0 | 40.7 | 208.4 | 10.6 | 2.5 [2.2, 2.8] | 1.9 [1.7, 2.1] | 0.4 | 0 |
| Diffusion Policy alone (20k, 3 training seeds) | target, 3 smoke, 100 seeds | 74/900 (8%) | 30.9 | 0 | 10.1 (86.4) | 0 | 41.0 | 215.6 | 11.5 | 1.6 [1.3, 1.9] | 1.2 [1.0, 1.5] | 0.2 | 0 |
| Rules + SAM 3 + policy (sentence 20k) | target, 3 smoke, 50 seeds | 63/150 (42%) | 24.1 | 0 | 7.9 (not logged) | in wall | 32.0 | 138.4 | 11.4 | 10.4 [7.8, 13.7] | 7.9 [5.9, 10.3] | 1.8 | 0 |
| Rules + SAM 3 + policy (points_2d 20k) | target, 3 smoke, 50 seeds | 60/150 (40%) | 24.3 | 0 | 8.0 (not logged) | in wall | 32.3 | 174.9 | 11.0 | 9.9 [7.4, 12.4] | 7.4 [5.6, 9.4] | 1.4 | 0 |
| Flash-Next + policy, sentence, as written | target, 3 smoke, 1000-1019 | 9/60 (15%) | 29.0 | 2.1 | 9.5 (not logged) | 0 | 40.6 | 149.0 | 10.9 | 3.1 [1.2, 5.7] | 2.2 [0.9, 4.0] | 0.6 | 1.3, 2.0k |
| Full system, sentence (canonical words) | target, 3 smoke, 1000-1019 | 27/60 (45%) | 24.0 | 7.3 | 8.0 (not logged) | 0 | 39.4 | 128.7 | 12.0 | 11.2 [7.4, 16.4] | 6.9 [4.8, 9.5] | 2.1 | 2.1, 4.1k |
| Flash-Next + policy, p2, as written | target, 3 smoke, 1000-1019 | 14/60 (23%) | 27.9 | 2.1 | 9.1 (not logged) | 0 | 39.2 | 141.5 | 12.3 | 5.0 [2.6, 8.2] | 3.6 [1.9, 5.8] | 1.0 | 1.5, 2.5k |
| **Full system, p2 (canonical + pointer)** | target, 3 smoke, 1000-1019 | 35/60 (58%) | 20.2 | 6.8 | 6.7 (not logged) | not logged | 33.7 | 110.2 | 11.2 | 17.3 [12.0, 24.5] | **10.4 [7.5, 13.9]** | 3.2 | 2.4, 4.6k |
| HexaShell: policy alone (scripted run_skill, all18 300k) | pretrain, 3 smoke, 1000-1009 | 7/30 (23%) | 26.9 | 0 | 8.8 (10.2) | 0 | 35.8 | 42.7 | 13.7 | 5.2 [1.9, 9.4] | **3.9 [1.5, 7.1]** | 3.3 | 0 |
| HexaShell: agent alone (William) | pretrain | not available: his records are not readable from our account | | | | | | | | | | | |
| HexaShell: agent + policy, prompt v2 | pretrain, 3 smoke, 1000-1009 | 3/30 (10%) | 23.9 | 470.8 | 0.9 (0.9) | 3.8 | 499.4 | 496.2 | 17.8 | 2.5 [0.0, 5.7] | **0.1 [0.0, 0.3]** | 0.1 | 33.3, 633k |
| HexaShell: agent + policy, prompt v3 | pretrain, 3 smoke, 1000-1009 | 7/30 (23%) | 26.2 | 186.8 | 5.0 (4.9) | 3.0 | 221.0 | 216.3 | 18.8 | 5.3 [2.1, 9.8] | **0.6 [0.2, 1.3]** | 0.6 | 20.7, 348k |
| HexaShell: agent + policy, prompt v4 (partial) | pretrain, OpenDrawer 1000-1005 | 2/6 (33%) | 31.0 | 332.5 | 8.5 (8.1) | 0.4 | 372.4 | 365.1 | 18.1 | 6.5 [0.0, 17.0] | 0.5 [0.0, 1.6] | 0.5 | 7.8, 94k |

CSVs: the policy and commander rows read the results CSVs named in `scripts/timed_metrics.py` `groups()`. The
HexaShell rows read `results/2026-11-29_timed_hexashell_*.csv`, extracted from the records in
`$PROJ/apollo-lab/HexaShell_bench/results/agent_plus_policy_pretrain/` and `$ROOT/runs/hexashell_bench/` (newest record
per task and seed, invalid and cut-off records excluded as in `docs/system_benchmark.md`).

PROBE_SECTION

## What it says

- **On the real clock the policy alone completes about 10 tasks in 10 minutes** (18 tasks, 51%, 31 s per episode),
  **the full system with the pointer about 10** (smoke tasks, 58%, 34 s), and the same p2 policy with perfect points
  about 14. The full system's LLM adds 7 s per episode (2.4 calls); it costs about a quarter of the throughput
  against simulator commands, in exchange for working without them.
- **HexaShell's agent is the slow part, not the policy.** Agent plus policy completes 0.1 (v2) and 0.6 (v3) tasks in
  10 minutes; policy alone in the same harness, same kitchens and seeds, 3.9. LLM time dominates the episode
  (86 to 95%: 187 to 471 s against 24 to 26 s of motion). On the robot clock alone the gap closes (2.5 to 5.3 against 5.2):
  the agent's moves are not slower, its thinking is. A timed table therefore separates the conditions far more than
  success does (7/30 against 7/30 for v3 and policy alone).
- **Robot time to success is about 11 to 13 s for the policy** (whatever produced the command) and 18 to 19 s when
  HexaShell's agent is in the loop (manual moves before or after the skill).
- **Diffusion Policy is slow on every clock** (1.2 to 1.9 tasks in 10 minutes, against 10.0 for DEM on the same 18 tasks): low success, and its failures run to
  the horizon. Its run compute (74 to 86 s per episode, contended) is 2.5 times DEM's.
- **Sim wall time is not a usable system metric here.** It is 4 to 7 times robot time for packed runs (rendering 3
  cameras per step plus contention) and close to real time only for HexaShell's one-episode jobs (skill wall 1.06 to
  1.11 s per robot second; policy alone 1.53).

## Caveats

- Real s is an estimate. It assumes the robot waits for every policy chunk and every LLM reply, and moves exactly as
  in simulation. It leaves out what a real robot adds (resets, slower safe speeds, camera latency) and what it saves
  (no rendering). With chunks computed while the previous one runs, the policy term drops out.
- LLM s is Yale's shared endpoint (Qwen3.8-Flash-Next), with load we do not control; the endpoint was down for hours
  on Nov 29 and per-call times rose in the full-system batch (docs/vlm_commander.md). Gateway-lost seconds are
  excluded for HexaShell.
- The commander does not log policy compute or the pointing model's time; those rows use the clean estimate and the
  probe's measured pointer time. Rules + SAM 3 rows include SAM 3 and the scene build in sim wall.
- HexaShell v2 and v3 ran SAM 3 on an A40 (0.05 to 0.11 s per call); v4's later seeds run SAM 3 on CPU (0.16 to
  1.56 s), so v4 perception will rise. v4 has 6 of 30 episodes.
- Different splits do not compare: HexaShell rows are the pretrain split (new kitchens; policy alone 23% there
  against 55% on the target split's smoke tasks). Compare HexaShell rows with each other, target rows with each other.
- Small samples: 30 or 60 episodes per row give wide intervals (shown). Policy rows have 300 to 1800.
- Agent alone (condition a) is missing: William's records are in `/home/wpg7` (not readable). His 7 OpenDrawer
  episodes were 0/7; their timing needs his `result.json` files.
- Not run: GPU policy timing, a real robot, agent-alone timing, async chunk execution.
