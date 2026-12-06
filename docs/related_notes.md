# Related work notes

Reading notes for the command format question: what should a high-level agent send a low-level policy, and is the policy retrained for each format? Written 2026-11-26 (task E6).

Each entry says how much was read. "Read in full" means the main text was read end to end. "Skimmed" means sections were found by search and read in part. "Abstract only" means nothing past the abstract.

## X-Harness (arXiv 2611.34778)

Lai, Zhong, Li, et al. "Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents." https://arxiv.org/abs/2611.34778. Code and logs: github.com/google-research/x-as-policies.

**What was read.** Read in full: abstract and main text, sections 1 to 7 (from the arXiv HTML version). Read: Appendix D (models), the Table 4 checkpoint list and Appendix F.1 (action level numbers). Skimmed by keyword search: the rest of the appendices. Caveat: the HTML-to-text step dropped inline math, so a few numbers in the main text were lost. The numbers below come from tables that came through intact.

**What they test.** They define the "policy harness" as everything between the VLM (vision-language model) and the low-level policy: the context the VLM gets, its tools, whether it writes policy code or acts in the loop, and when it is called. They run over 470,000 rollouts on 8 simulated benchmarks (RoboCasa365 is one), with 6 VLMs and 15 VLA (vision-language-action) or WAM (world-action model) checkpoints. Study 1 is the part closest to our question. It compares what the VLM outputs: raw 3D gripper poses, key poses plus a motion planner, language sub-goals to a VLA, and language sub-goals plus a 2D target point marked on the image. On RoboMME with Gemini Flash (Table 6a): raw poses 13.1%, key poses 17.3%, language sub-goals 34.0%, sub-goals plus target point 51.9%, VLA alone 46.5%. With oracle sub-goals from the simulator, target-marked reaches 83.1% against 49.6% for language only. On two-arm RoboDojo, VLM-predicted gripper poses score 0.7% to 3.3% while calling the VLA scores 40% to 45%. Their takeaway: VLMs know what to do but not how to move, so send sub-goals (best with a 2D target point) or let strong VLMs write code that queries 3D perception tools. The other six studies cover context, call timing, templates against free-form code, code evolution and run-time rescue. They matter for the agent side but not for the command format.

**Do they retrain per format?** No. No model is trained or fine-tuned in the study; all VLAs are frozen public checkpoints. The language-only versus target-marked comparison does use two different checkpoints, "MME-VLA, language-only sub-goal" and "MME-VLA, target-marked sub-goal", from the RoboMME authors' suite. So each format runs on a policy trained for it, but those policies came from another group, and the paper does not say whether they were trained on matched data and compute. They tested no 3D point or pose-path format sent to a learned policy. 3D targets go only to motion primitives.

**Relevance to us.** This is the strongest evidence that a 2D point beats plain language, but it covers only two formats, on one benchmark, using someone else's checkpoints. Our gap: five formats, each with a policy retrained under matched data and compute.

## GR00T 2 white paper (NVIDIA, November 2026)

NVIDIA. "GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation." White paper PDF: https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf (project page https://research.nvidia.com/labs/gear/gr00t-2). I did not find an arXiv ID.

**What was read.** Read in full: Section 2 (overview), Section 3.4 (Agentic GR00T 2), Appendix G (G.1 skill composition, G.2 visual steering, G.3). Skimmed: the table of contents and introduction. Not read: Sections 3.1 to 3.3, 3.5, 4 and the other appendices (data, RL, humanoid, infrastructure).

**What they test.** GR00T 2 is a 2B-parameter world-action model built on Cosmos-Predict2.5. It takes camera video, robot state and a language instruction, and predicts future frames plus an action chunk. Section 3.4 states the interface question directly: "what the interface between them should be, that is, what the agent sends to GR00T 2 for each step; we refer to this interface as the WAM API." They compare three settings on real YAM (two-gripper) and Dexter (two-hand) robots, with GPT-6 Astra as the agent:
1. GR00T 2 given the original task instruction.
2. GR00T 2 given the agent's per-step language instruction.
3. A point-conditioned GR00T 2 given the agent's per-step language plus a grasp point and a release point, drawn as arm-colored markers on one camera image.

Results (Table 22): YAM short-horizon pass@1 41.7% / 55.6% / 83.3%; Dexter 29.7% / 32.8% / 70.3%; YAM trash sorting 0/20 / 0/20 / 17/20; Dexter trash sorting 0/20 / 1/20 / 9/20. Points help most on spatial, exclusion and ordinal references. They help least on grasp and action references, because the markers say where but not how. Points also cut wrong-bin releases sharply. Agent cost is about $0.14 to $0.35 per episode, and the robot waits for the agent 29% to 38% of the time (Table 24). A simulation test on 45 LIBERO-PRO tasks uses an earlier, richer interface: a time-colored end-effector path plus a disc at the next grasp or release point, with markers computed from the simulator. It raises success from 69.6% (language-only checkpoint) to 85.0%. The same point-trained checkpoint with nothing drawn gets 72.5%. Separately, Section G.1 runs GR00T 2 as a language-prompted MCP tool inside code-as-policy programs. It reports 88.0% on RoboCasa365 with RL plus the agent, against 85.6% for HexaShell 1.5 on the same leaderboard (Table 19).

**Do they retrain per format?** Yes, for two formats. Each point-conditioned checkpoint is mid-trained from the pretrained model for 20k steps. "For each, we also train a language-only checkpoint on the same data, cameras, schedule, and compute, without markers." Point labels come automatically from grasp and release events in existing demos, projected into the camera. This is the same matched-retraining design we plan, but with only language against 2D points (plus the path variant in simulation). They did not test structured text, 3D points or a 3D pose path as separate retrained formats. The simulation path variant was compared only against language.

**Relevance to us.** This is the closest prior work to our design, and we must cite and position against it. Our difference: five formats instead of two, including 3D formats; all in one benchmark (RoboCasa); one small policy (DEM); and full success/time/token accounting against the agent alone.

## Shorter entries

- **RT-Trajectory** (arXiv 2311.01977). Abstract only. Conditions a policy on a rough 2D trajectory sketch drawn on the image. It generalizes to new tasks better than language- or goal-image-conditioned policies. The sketch can come from humans, image generators or waypoint generators. This is the 2D path format, trained into the policy.
- **HAMSTER** (arXiv 2502.05485). Abstract only. A hierarchical VLA in which a fine-tuned VLM outputs a coarse 2D end-effector path that guides a 3D-aware low-level policy. It reports about 20% average gain across seven generalization axes on real robots. Fixes one interface (2D path) rather than comparing formats.
- **MolmoAct** (arXiv 2508.07917). Abstract only. One model reasons through depth-aware perception tokens, then an editable 2D trajectory trace, then actions. The trace makes it steerable. This is a single-model, not agent-plus-policy, design.
- **PointVLA** (arXiv 2503.07511). Abstract only. Despite the name, this is about point *cloud* input injected into a frozen VLA action expert, not point-conditioned commands. Probably not relevant to the command format question.
- **RoboMME / MME-VLA.** Not read. X-Harness uses its language-only and target-marked sub-goal checkpoints, so its paper may describe how those two policies were trained. Worth finding.
- **GAE (pose-path conditioning).** Not found. `docs/first_runs_plan.md` cites "GAE" for pose-path conditioning and noise on points and poses. A web search did not identify the paper, and I did not guess. Adi should supply the full title or arXiv ID.

## GAE (arXiv 2510.03896)
"GAE: Unleashing Physical Potential of VLM with Generalizable Action Expert", Liu et al., ICML 2026 (per Adi's notes). Read in full by Adi with Claude on Nov 26 (notes outside this repo); this entry restates only what those notes say. A fine-tuned VLM writes a short path of 3D gripper poses; a separate policy, trained once on 150k trajectories and then frozen, follows the path while seeing only an uncolored point cloud. Training adds noise to the poses. Its success drops from 0.57 to 0.33 at 10 cm of depth noise. No LLM agent, tools or time per task. It does not retrain the policy per command format. Our `pose_path` and `points_3d` formats are in its style; our noise settings (1 cm and 10 cm depth noise) follow it.

## Verification, Nov 29

Standing order: open and verify every paper cited before using a number from it. This section covers every paper that `~/Desktop/APOLLO-Lab/research/litreview-2026-11-27/00_SYNTHESIS.md` and the internal findings cite for a number or a claim, plus the papers already in this file. It re-checks file 48 of that folder (Nov 28) against the sources rather than trusting it.

**What was run.** For 62 arXiv IDs: `curl` of arxiv.org/abs (title, authors, date, version, comment field) and arxiv.org/html (full text, converted to plain text), then a search for each number and a read of the table or paragraph around it. GR00T 2: the NVIDIA white paper PDF (pdftotext). HexaShell and the TRI repo: README from GitHub. Venues: the arXiv comment field, then the icml.cc 2026 paper list and oral list. OpenReview's API returned a challenge page, so nothing on OpenReview was opened. No web search was used. Read depth: "table/paragraph" means the table or paragraph holding the claim was read, not the whole paper. All 62 IDs exist and their titles and first authors match what our files say.

### Wrong or needs rewording

| # | Where we use it | As written | What the source says | Status |
|---|---|---|---|---|
| W1 | Synthesis sec. 4 ("HexaShell no skills 43.8 on composite-seen", from file 12) | 43.8 | HexaShell v3 Table 4 and README: no skills 65.6 atomic / **50.6 composite seen** / 61.0 composite unseen / 59.3 overall. "With nothing written for any task, HexaShell succeeds in 65.6% of the atomic, 50.6% of the composite seen and 61.0% of the composite unseen test episodes, 59.3% overall." | Wrong: use 50.6 |
| W2 | Synthesis sec. H5 / file 46 (GuidedVLA, 2605.12369) | "success rises 61.3 to 74.6 as the mass ratio goes 0.25 to 1.0" | Fig. 6(a), LIBERO-Plus layout track: "as the proportion of attention focused on task-relevant object regions increases, success rises from 61.3% to 77.4%". 74.6 is a VLA-Adapter cell in another table. | Wrong: use 61.3 to 77.4 |
| W3 | Synthesis sec. 2 point 2 ("0.79 per skill chained to 0.076 over three skills"), and the "published seam factor 0.37 to 0.39" in file 64 | presented as the typical chain | 2610.10810 Sec. V: "The collapse is noticeably seen on some chains where chain success falls 0.885 to 0.343 to 0.076", inside the 10 "catastrophic chains (base-policy L2 <= 0.30)" chosen for analysis. "Across the full benchmark, OSS induces a mean Ratio Performance Delta ... of 0.45 over one seam and 0.51 over two; the catastrophic chains are the severe tail of that distribution." | Numbers right, use wrong: 0.076 is the worst-case tail. A seam factor from it (about 0.37) is pessimistic; the benchmark mean drop is 45% over one seam. The LADDER value (0.269 = 0.854^2 h, h about 0.37) still stands. |
| W4 | Synthesis sec. 1 (uni-robot-agent 2611.01560) | "RoboDojo 25.0% success at 95.5 min and $1.09 per episode on Qwen Cloud" | 25.00% SR and 31.39 Score (Table 1) and "$1.09 per episode" (Sec. 6.1) are right. 95.5 min is not per episode: "Astra reaches a score of 25 after 42.6 minutes, while Qwen and DeepSeek take 95.5 and 99.2 minutes" (Fig. 13, progress over time). The $1.09 is priced from Alibaba Cloud's Qwen3.8-Flash list price (App. C, Table 5), not a measured bill. | Wrong wording: drop "95.5 min per episode" |
| W5 | file 56 / synthesis H5 (Hermann et al. 2310.16228) | quote "availability can override predictivity" | Not in the paper. Closest sentence (Conclusion): the theory "predicts that availability can trump predictivity". | Paraphrase only; do not put it in quotes |
| W6 | Synthesis sec. 3, H4.5 (HexaShell as agent alone) | "HexaModel-27B 20.4% vs 59.3% for GPT-6 Astra" | 20.4 is in the HexaShell README table (HexaModel-27B, RoboCasa365, no skills), not in the arXiv v3 text. Base Qwen3.8-27B scores 5.3. | Verified, but cite the README, not the paper |
| W7 | related_notes (X-Harness, RoboDojo) | "calling the VLA scores 40% to 45%" | Table 6(c): 44.7 / 40.0 / 43.3 (Flash / Sonnet / Opus). Also in the table: VLA alone (pi0.5) 50.7, higher than every VLM-plus-VLA row. | Verified; add that the VLA alone scores higher |
| W8 | file 48 V23 (CAP) | "Oracle single try 83 / 81 / 96 ... Table 1" | 83 / 81 / 96 are Stretch rows of Table 1; the VLM-anchor numbers 81 / 80 / 97 are only in the Sec. 4.1.2 text and Fig. 6, not Table 1. | Verified; cite Sec. 4.1.2 / Fig. 6 for the VLM numbers |

No number in the internal findings was wrong (see the flag added there).

### Verified (number or claim found as stated)

| Paper (arXiv, venue as printed) | Claim we use | Location and quote or values | Depth |
|---|---|---|---|
| X-Harness 2611.34778 (Lai et al., v1 Nov 25 2026; no venue) | Table 6(a) RoboMME, Flash: raw poses 13.1, key poses 17.3, sub-goals 34.0, + target point 51.9, VLA alone 46.5 | Table 6(a), exact values | table |
| X-Harness | Oracle 83.1 target-marked vs 49.6 language | App. F.1: "Oracle simulator-derived sub-goals establish an upper bound of 83.1% for target-marked sub-goals versus 49.6% for language-only sub-goals (Figure 11a)" | paragraph |
| X-Harness | 470,000 rollouts, 8 benchmarks, 6 VLMs, 15 checkpoints | Abstract: "over 470,000 rollouts across eight simulation benchmarks, six VLMs, and 15 VLA/WAM checkpoints" | abstract |
| X-Harness | Depth: VLA-calling 76.4 to 66.9 (-9.6) vs primitives-only -29.8, +20.3 gap | App. "VLA calls buffer depth estimation noise", Table 11: "retaining 66.9% overall (-9.6 vs. -29.8 points for primitives-only), a +20.3-point robustness advantage" | paragraph |
| X-Harness | Calling a VLA helps weaker VLMs | Fig. 2(d) caption: "Under LIBERO-PRO shifts, calling the VLA helps weaker VLMs"; Table 6(d) Flash 10.6 to 36.2, Sonnet 33.8 to 39.4, Opus 56.9 to 48.4 (hurts Opus) | table |
| X-Harness | Checkpoints are RoboMME's, frozen; no training | Table 4 lists "MME-VLA, target-marked sub-goal" and "language-only sub-goal"; App. F.1 text says "rows 3-4 of Table 5" (their typo) | table |
| GR00T 2 white paper (NVIDIA, Nov 2026, no arXiv ID) | Table 22: YAM 41.7 / 55.6 / 83.3 (n = 144); Dexter 29.7 / 32.8 / 70.3 (n = 64, earlier model); YAM trash 0/20, 0/20, 17/20; Dexter trash 0/20, 1/20, 9/20 | Table 22, exact values | table |
| GR00T 2 | Matched retraining | App. G.2: "For each, we also train a language-only checkpoint on the same data, cameras, schedule, and compute, without markers"; 20k steps, AdamW, lr 5e-5 | paragraph |
| GR00T 2 | Agent is GPT-6 Astra, zero-shot | App. G.2: "We use GPT-6 Astra as the agent, zero-shot and with one conversation per episode" | paragraph |
| GR00T 2 | Cost: $0.14 to $0.35 per episode, 29 to 38% waiting; YAM visual: 9 turns, 7.5 s per turn, $0.26, 38%, 186 s | Table 24 (medians over 20 trash-sorting episodes) | table |
| GR00T 2 | Policy call about 0.6 s (0.14 s with TensorRT) | App. G.2: "about 0.6 s per policy call ... with TensorRT on Dexter (about 0.14 s)" | paragraph |
| GR00T 2 | LIBERO-PRO sim: 69.6 / 85.0 / 72.5 on 45 tasks, 448 episodes, earlier path + disc interface | App. G.2: "raise success from 69.6% (312 of 448) ... to 85.0% (381), while the same point-conditioned checkpoint with nothing drawn reaches 72.5% (325)" | paragraph |
| GR00T 2 | Points help least on grasp and action references | App. G.2 Limitations: "The points specify spatial targets and the acting arm, not a manipulation strategy, which limits the gains on grasp and action references" | paragraph |
| GR00T 2 | RoboCasa365 88.0% vs HexaShell 1.5 85.6% | Sec. 3.4 and Table 19 (leaderboard as of Nov 6, 2026) | table |
| GR00T 2 | 2B, built on Cosmos-Predict2.5 | "GR00T 2 is built on Cosmos-Predict2.5-2B" | paragraph |
| HexaShell 2610.23479 v3 (Gao et al.; no venue) | 59.3 / 85.6 RoboCasa365; 65.6 / 91.1 atomic | Abstract and Table 4; README: "50 tasks, test seeds 20-49 of the pretrain50 split", official protocol "which we did not run" (App. A.1) | table |
| DEM 2609.18374 v2 (Sun et al.; no venue) | 55.6% on 18 RoboCasa tasks; Table IV 11.3 none / 37.4 one-hot / 55.6 NeoBERT; 417M params, 195M per step, 6.1 ms | Abstract, Table II, Table IV | table |
| GAE 2510.03896 v2 (Liu et al.; ICML 2026 per icml.cc list, not on arXiv) | 0.57 to 0.33 at 10 cm depth noise; 150k trajectories | Table 6 average: GAE 0.57 (0 cm), 0.49 (1 cm), 0.33 (10 cm), 0.21 (50 cm); IK 0.42 / 0.30 / 0.11 / 0.04. Noise is Gaussian with max amplitude sigma_max. "150k trajectories from both simulation and real-world robots" | table |
| RoboMME 2603.04639 v3 ("Accepted to ICML 2026"; Oral on icml.cc oral list) | Table 12: oracle SimpleSG 49.58 / GroundSG 84.08; Gemini 23.25 / 11.56; Qwen 29.00 / 32.70 | Table 12, exact values | table |
| BEHAVIOR-Spatial 2610.34051 v2 | 41.6 baseline, 47.1 to 48.8 predicted dots, 60.3 oracle; 469 episodes; 29 to 39% of the oracle gain | Table S7 and text: "These improvements recover approximately 29-39% of the gain from oracle dots" | table |
| Predicted Futures 2610.09309 | Goal error 12.8 +/- 34.0 mm to 456.9 +/- 158.3 mm; analyses kept separate | Table I; Sec. IV: "These analyses separate planner-delivered goal error from controller sensitivity, while task success reflects their combined effect" | table |
| 3D HAMSTER 2606.31329 v2 (IROS 2026, printed) | 5 cm Both: Sonnet-4.6 0.7, GPT-5.2 2.7, Gemini-3.0-Pro 16.2 (RGB); Colosseum 44.8 vs 38.8 | Table II; Colosseum table | table |
| CAP 2602.09017 | 83 / 81 / 96 human, 81 / 80 / 97 Gemini Robotics-ER 1.5, 90 / 91 / 98 with retry; RGB-only 58 vs 96; VLM picks a pixel, depth lifts it | Sec. 4.1.2, Table 1, Table 3; Sec. 3: "we deproject the 2D pixel (u,v) using the depth map value" | paragraph |
| Atomic Policy 2611.32813 | 78.7 / 64.0, without points 0.0 / 4.4; MolmoPoint-8B gives the point; Qwen3-VL-235B 47.7 / 8.6; 128.6 s vs 61.6 s | Tables 2 and 3; Sec. 3.2: "MolmoPoint-8B grounds this query"; App. D | table |
| RUIBench 2611.31115 | Claude Code per-action Pose 75.3, Point 61.3; Codex 74.7, 64.0; program Point 79.3, Pose 72.0; 45.3 to 80.7; same 24 tools | Table 3; Sec. 5.2; App. B: "Every RUI offers the same 24 tools" | table |
| PROVE 2611.33733 | 69.09% simulator vs human agreement; VLM judge 86.12% | Abstract | abstract |
| Proprioceptive Anchor 2611.17658 v2 | Offset sensitivity exceeded alpha in all 15 gated policies; full following held for 8 | Abstract/Sec. 1: "exceeded alpha in all 15 policies that passed the registered gates ... held for 8 of them" | paragraph |
| Agent psychometrics 2604.00594 v2 | AUC 0.930 vs 0.852 baseline, 0.949 oracle; cannot generalize to new LLMs or scaffolds | Table 4; "our method cannot generalize to entirely new LLMs or scaffolds" | table |
| LangForce 2601.15197 v7 ("ICML 2026") | Vision-only 44.7 vs 47.8 on 24 GR1 tabletop tasks; LIBERO-Goal 9.8 vs 97.4 | Table 2 average 44.7 (Sec. 2.1 text says 44.6); LIBERO table | table |
| Pigey 2607.21725 (Galanti, Shah, Dao) | Policy weights fixed, loop varied; LIBERO-PRO 12.8 to 53.3 | Abstract; Sec. 1: "We hold the robot, cameras, scenes, demonstrations, and policy weights fixed" | paragraph |
| RoboEvo2 2611.34675 | 11.0 to 84.1, 30.4 to 90.5, $430.63 to $98.92 | Abstract and Sec. 4 | paragraph |
| JiL 2611.30188 | Calibrated takeover; 57.6% fewer failures at 30% agent budget | Abstract | abstract |
| AdaRSI 2610.20474 v2 | Composite-unseen 4.6 to 13.3 | Abstract | abstract |
| H2E 2611.16246 | +15.6 and +11.1; 3.7x faster; zero LLM tokens | Abstract | abstract |
| Detecting Is Not Choosing 2611.29553 (CoRL 2026 workshop, printed) | Real estimators lose more than their median predicts; 3.18 mm removes 70% of the gain on LIBERO-Spatial | Abstract and Sec. 1 | abstract |
| RoboClock 2611.32233 | Motivates, does not test, VLM planner + VLA | Sec. 7: "These complementary strengths motivate coupling a VLM planner with a learned VLA/WAM controller" | paragraph |
| VLA-OS 2506.17561 | Labels by projecting simulator gripper positions | App. B: "project 3D gripper positions into 2D image coordinates" | paragraph |
| Steerable VLA Policies 2602.13193 v3 | Gripper traces dropped because the VLM is poor at them | App. B: "not grounded gripper traces, as the VLM performs poorly at providing them" | paragraph |
| Harness VLA / RPent 2607.08448 v5 | RoboCasa365 Codex 92.2 / 61.3 / 13.8 / 57.2 with frozen RLDX-1 | Table (RoboCasa365) and Sec. 4 | table |
| Bridging Frontier Reasoning 2610.03615 | RoboCasa365 oracle 0.169 task label, 0.406 subtask, 0.517 hierarchical + multi-aspect; real harness 65% (52/80) vs 51.25%; 40 to 60% less time | Table 2; Sec. 5 | table |
| What Matters 2606.10267 v2 | Qwen3-VL 4B 76.0, 8B 70.7, 32B 73.3; narrow-FT pi0.5 32.0 vs 73.3 | Table 2 | table |
| SEAR 2610.18792 | pi0.5 in toolbox, 2% of policies call it; 16% vs 54% | Sec. 5.2: "only 2% of no-library RoboLab policies call the pretrained pi0.5 ... scored 16%, against 54%" | paragraph |
| CAPEX 2609.33007 | 18 atomic RoboCasa tasks; 12.5 to 53.6%, 244 to 37 requests, 39.7 to 6.6 min, $9.15 to $1.83 per success | Abstract; Sec. 4.1: "18 atomic RoboCasa tasks from the Robocasa365 target dataset" | abstract |
| Next-Manip 2611.32533 | xArm 7, 4 tasks, 77.5 vs 28.75; pi0.5 LoRA on 50 demos | Sec. 4 (real): "xArm7"; "fine-tuned for each task using LoRA on 50 demonstrations" | paragraph |
| BAPL 2611.32238 | 98.4% RoboTwin; Opus 5.5 high 98.7% at $1.53, Sol 85.0% at $0.26; 18.2 min median, 93% LLM time | Abstract; cost table; Tab. S15 | table |
| AMP1 2611.09892 v4 | Flash-Next 64.9%, best open model; Opus 5.5 82.8% on RoboLab-120 | Sec. 4 | paragraph |
| Qwen3.8-Flash-Next (HF model card, not a paper) | 125B total, 6B active | Card: "125B with 6B activated, plus 51B n-gram embedding and 4B MTP"; HF API: 180.0B parameters in safetensors | card |
| Bring My Cup 2512.20014 v3 ("ICML 2026") | Table 17: drawn point 32.0 vs tinted mask 83.5 | Table 17, WidowX SR column (Google Robot: 20.5 vs 62.7) | table |
| BRACE 2608.01428 (ICML 2026 on icml.cc) | Qwen2.5-14B planner + OpenVLA on a PiPER arm; PickFruit 10/25 vs 6/25 | Tables 31, 32 | table |
| Any3D-VLA 2602.00807 v2 ("ICML 2026") | 62.5% zero-shot real, +29.2 over best baseline | Sec. 1 | paragraph |
| PRISM 2610.29432 (ICML 2026 on icml.cc) | Clean sim depth 38.9% real vs 92.1% with PRISM | Table 3 and abstract | table |
| Direct Action-Head Injection 2606.27663 v2 ("Accepted at CoRL 2026") | LIBERO-PRO task perturbation: visual marker 40.3, text 42.5, 2D AdaLN 47.7, 3D AdaLN 77.5, base 31.2 | Main table | table |
| LADDER 2610.18053 | 85.4% at 1 subgoal to 26.9% at 2 | Sec. 4 | paragraph |
| Seams 2610.10810 ("Submitted to ICRA 2027") | 0.885, 0.343, 0.076; skills 0.79 | Sec. V and Table I (see W3 for how to use it) | paragraph |
| TRI self-improve repo README | 92.0% harness + S1 on 50 target tasks, seeds 0-2, pretrain50 kitchens; 53.7% target-split arm; raw records deleted 2026-11-24 | README "Harness + S1 on Ray, 2026-11-21" | README |
| HAMSTER 2502.05485 v4 | About 20% average real gain over seven axes | Abstract: "an average of 20% improvement in success rate across seven different axes of generalization over OpenVLA" | abstract |
| RT-Trajectory 2311.01977, MolmoAct 2508.07917, PointVLA 2503.07511 | Descriptions in "Shorter entries" above | Abstracts match | abstract |
| Hermann and Lampinen 2006.12433, Zhang, Latham, Saxe 2312.00935 ("ICML 2024 camera ready"), Hermann et al. 2310.16228 ("ICLR 2024") | Exist; used only as mechanism background | Abstracts | abstract |
| PIVOT 2402.07872, Bel 2611.27222, RoboLiveMem 2611.30047, Hu-Kallus-Mao 2011.03030 | Exist; titles match | Abs pages | abstract |

### Not verified
- Pigey ICLR 2027 version, 16.7% direct vs 84.0% (OpenReview forum 2zX3QlhRpz): OpenReview returns a challenge page. Cite only the arXiv numbers (12.8 to 53.3) until Adi opens it in a browser.
- Hu, Kallus, Mao in Management Science: not printed on arXiv.
- LeRobot Multitask DiT "~450M": software docs, not opened. Count from our own config.
- "12+ papers in six weeks" on agent plus policy: our own count, not a citation. The list below has 18 dated Oct 2 to Nov 25, 2026.
- Claims of absence ("no published case tests ..."): a search can only show absence weakly; not re-run today.

### Concurrent agent-plus-policy preprints (an LLM or VLM agent calls a learned low-level policy)

These are concurrent preprints, not prior work. We cite them and say how we differ. Our design, the reference for each line: we **retrain the policy for each command format** with matched data and compute (sentence, structured text, 2D points, 3D points, pose path); we **measure** command format, pointing tolerance (point-error sweeps) and agent strength (perfect vs model-written commands); and we use **cheap small local models** (an 8B open commander on our own GPU, a sub-0.5B policy trained in sim). One caution: X-Harness also runs zero-API local models (quantized Qwen3.6 27B and 35B, Sec. 6.2), so "local" alone is not a difference; "small" (8B) and the per-format retraining are.

| Preprint | What it does | How we differ |
|---|---|---|
| GR00T 2 agentic section (NVIDIA white paper, Nov 2026) | GPT-6 Astra sends language plus grasp/release pixel points to a 2B WAM; matched language-only checkpoint | They retrain for 2 formats; we retrain for 5 including 3D, measure tolerance, and run perfect and agent commands on the same tasks with a local 8B agent |
| X-Harness 2611.34778 (Nov 25) | 470k rollouts on harness design; VLM calls frozen VLA/WAM checkpoints | No policy is trained; formats compared on someone else's checkpoints; no tolerance curve |
| Harness VLA / RPent 2607.08448 (Jul, v5) | Coding agent calls `vla_act` over frozen RLDX-1 / pi0.5 | Frozen multi-billion VLA, language only, frontier agent |
| RoboHarness-Zero 2611.30550 (Nov 23) | GPT-6 Astra rewords instructions for five frozen VLAs | Language only, frontier monitor; its own stated gap is a smaller monitor, which we test |
| ChunkAct 2610.18874 (Oct 13) | Agent memory compiled into typed chunks over Harness VLA | Frozen pi0.5, frontier planner, no format study |
| Reasoning on Call 2611.26341 (Nov 19) | Learned monitor calls GPT-6.1 Sol on events over FastWAM | Millions of frontier tokens per episode; one command type |
| Agent on Guard 2611.30101 (Nov 23) | GPT-6 Astra decides when a frozen policy runs or code takes over | No command channel to the policy; frozen large policies |
| RoboThink 2611.30111 (Nov 23) | Frozen VLM sends templated text feedback; only a 1B action module is trained | One text channel; sim only; no format comparison |
| JiL 2611.30188 (Nov 23) | Calibrated success token on a frozen WAM triggers a System 2 agent | Policy-to-agent signal, not agent-to-policy commands |
| Next-Manip 2611.32533 (Nov 24) | A classifier picks agent or policy per chunk; xArm 7 with 50 real demos per task | Frontier agents, real demos; no command format axis |
| BAPL 2611.32238 (Nov 24) | Trains pi0.5 for the agent's hand-off; commander-swap cost table | One interface, about 3B policy, frontier agents |
| RoboEvo2 2611.34675 (Nov 25) | Agent repairs failures, then trains pi0.5 on verified trajectories | Grows one language-commanded policy; frontier agent |
| AdaRSI 2610.20474 (Oct 14, v2) | Agent self-collects demos to train a specialist VLA | Large VLA, frontier agent, no cost or format numbers |
| H2E 2611.16246 (Nov 12) | Distills agent + VLA navigation sessions into the VLA | Navigation; removes the agent rather than shaping its commands |
| SEAR 2610.18792 (Oct 13) | Agents can call pi0.5 in a toolbox; 2% do | Shows agents may not call a learned tool; we measure the call rate |
| Atomic Policy 2611.32813 (Nov 24) | Frozen VLM + PDDL steer per-phase diffusion policies with MolmoPoint-8B points | One format (2D point), points from a separate pointer, hand-written phases; no matched language twin |
| InteractVLA 2611.22584 (Nov 17) | Test-time guidance steers a frozen flow VLA to a 6D target | No retraining; frontier agent |
| EBench 2610.35832 (Oct 26) | GPT-6 Astra direct control vs harness that calls a VLA/WAM | Frontier agent, frozen policies; horizon split only |
| Bridging Frontier Reasoning 2610.03615 (Oct 2) | Frontier instructor + local pi-family policy trained on dense language at several granularities | Varies language granularity, not format type; frontier instructor |
| Pigey 2607.21725 (Jul 23) | Agent loop around frozen pi0.5 and a TAMP grasp planner | Varies only the loop, not what the policy reads |
| RoboHarness-RL 2611.32016 (Nov 24) | RL-trained Qwen3.5-9B tool caller; LIBERO-Pro 57.8 to 73.3 | Not agent-plus-policy: Fig. 1 says it acts "through tool calls, without a VLA policy". Trains the commander; we freeze it and train the policy. Listed so a reviewer's "RoboHarness" is covered |

Agent-alone references, not agent-plus-policy: HexaShell 2610.23479, uni-robot-agent 2611.01560, AMP1 2611.09892, CAPEX 2609.33007 (agent as demonstrator), RUIBench 2611.31115 (analytic primitives).
