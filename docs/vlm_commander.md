# Open vision-language model as the commander (backlog 4)

An open vision-language model (VLM), served by vLLM on Bouchet at no cost, plays the agent: it looks at the
robot's camera images, writes one command, the trained policy runs it, and the model looks again. No Claude
CLI and no paid API. Written Sat Nov 28 2026.

## Pieces

| piece | where |
|---|---|
| env (Python 3.12, vLLM 0.11.0 with its own CUDA 12.8 torch) | `$PROJ/envs/vllm`, built by `setup/setup_vllm_bouchet.sh` as a `day` CPU job |
| weights | Hugging Face cache on scratch, `$SCR/cache/hf` (Qwen3-VL-8B-Instruct, Qwen2.5-VL-7B-Instruct) |
| server job | `policy/slurm/vlm_server.sbatch` (OpenAI-compatible API on `0.0.0.0:18400`, address file, idle guard) |
| agent loop | `policy/commander/open_model.py` |
| client job array | `policy/slurm/vlm_eval_array.sbatch` (one task per array index, one episode per process, `day` CPU nodes) |
| table | `scripts/vlm_summary.py` |
| unit tests | `tests/test_open_model.py` |

## Model

`Qwen/Qwen3-VL-8B-Instruct` (bf16, about 17 GB, fits one gpu_devel GPU). It is trained for pointing and
answers points in relative coordinates 0 to 1000, which do not depend on the image size. Fallback:
`Qwen/Qwen2.5-VL-7B-Instruct` (absolute pixels of the image it gets; run the client with `--coords pixel
--img-size 448`). Reason in `docs/decisions_log.md`. Sampling is greedy (temperature 0, seed 0).

## The loop (`open_model.py`)

1. Build the episode with `policy.commander.server.Episode` (same env, seed, policy load order and
   grading as the Claude commander). Seeds 1000 + i, as `policy/eval.py`.
2. Send the system prompt, the job (RoboCasa's instruction), the robot time, and the left, right and wrist
   images (256 x 256, upscaled to 512 before sending). vLLM's structured output forces one JSON object:
   `{"thought", "action": "run_skill" | "done", "command": {skill, object {name, camera, uv}, target, source,
   direction, max_seconds}}`.
3. Validate: unknown skill, missing required field or a point outside the image goes back to the model as
   "Command refused: ..." and costs a call. Fields the skill does not take are dropped.
4. Lift each point to 3D with that camera's depth (`Episode._lift`), run `run_skill` (the harness converts
   the command to the checkpoint's format: `to_sentence`, `to_policy_text`, drawn points or 3D points).
   `max_seconds` defaults to all the remaining robot time.
5. Send the new images (only the last 2 image sets stay in the context). Stop when the model says done,
   robot time runs out, or after 6 model calls.

The model always gives names and pixels, whatever the checkpoint's format, so the commander is the same for
every format and its pointing error is measured for every format (the sentence and kv_text policies ignore
the points). As in the Claude commander, a skill stops early when the simulator's success check fires; the
model is never told why it stopped.

Logged: every model call (`calls.jsonl`: prompt and completion tokens, seconds, reply) and `final.json`
(commands, sent text, grading-only point errors) in `runs/vlm_commander/<note>/<task>_<seed>/`. CSV columns:
`results/README.md` plus format, checkpoint, robot_seconds, n_skill, grasp_err_cm and place_err_cm (first
command; every command in `*_all`), llm_seconds, agent_status, model.

Formats: sentence, kv_text, points_2d, points_3d_rgb, points_3d. **pose_path is skipped**: it needs a timed
path of future gripper poses, which the model cannot produce from images.

## How to run

On Bouchet, from `$PROJ/apollo-lab/rua-harness`, after `squeue -u ak3288` shows gpu_devel free:

```
S=$(sbatch --parsable -p gpu_devel --time=01:30:00 policy/slurm/vlm_server.sbatch)
for f in sentence points_2d; do
  CKPT=$PROJ/checkpoints/fs_mse_$f/ckpt_0020000.pt TASKS="PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave" \
    EPISODES=10 sbatch --array=0-2 --dependency=after:$S policy/slurm/vlm_eval_array.sbatch
done
python scripts/vlm_summary.py --formats sentence points_2d --episodes 10     # after syncing results
```

The server stops itself 20 minutes after its last request (40 minutes if none ever arrives), so it never sits
idle for YCRC's 1-hour limit. Clients wait up to 60 minutes for `runs/vlm_server.txt`.

## Results

## Qwen3.8-Flash-Next (main commander, Nov 28)

The main commander for every agent experiment (docs/STANDING_ORDERS.md, "Commander model"); Qwen3-VL-8B
above stays as the weak-agent point. Open weights, Qwen community license, served by us at no cost.

| item | value |
|---|---|
| checkpoint | `Qwen/Qwen3.8-Flash-Next-FP8` (official FP8, 128 x 128 weight blocks, 186 GB on disk), in `$SCR/cache/hf` |
| model | 125B total, 6B active per token, 512 experts (10 per token), plus a 51B n-gram embedding and a 4B MTP head; vision encoder (images in), 262k context |
| env | `$PROJ/envs/vllm030`: Python 3.12, vLLM 0.33.0, torch 2.14.0+cu130, transformers 5.20.2. Built by `setup/setup_vllm030_bouchet.sh`. `$PROJ/envs/vllm` (vLLM 0.11, the 8B server) is untouched |
| driver | Bouchet 580.178 (CUDA 13.0), runs the cu130 torch |
| GPUs | 2 x H200 (141 GB each), `gpu_h200`, 12 CPUs (limit 6 per GPU), 320 GB RAM |
| job | `policy/slurm/vlm_server_flash.sbatch` (sets the knobs, then runs `vlm_server.sbatch`) |
| address file | `runs/vlm_server_flash.txt` (TAG=flash), port 18410, served model name `vlm` |

Flags (from the vLLM recipe, https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next, FP8 on Hopper, at TP2 instead of TP8):
`--tensor-parallel-size 2 --enable-expert-parallel --moe-backend triton --max-num-seqs 256 --enable-prefix-caching
--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --speculative-config {"method":"mtp","num_speculative_tokens":3}
--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
--default-chat-template-kwargs {"enable_thinking":false} --max-model-len 32768 --limit-mm-per-prompt {"image": 12}
--gpu-memory-utilization 0.92 --seed 0`. Plain TP does not work with the FP8 block size; tensor + expert parallel does.
`MTP=0` turns speculative decoding off, `THINK=true` turns thinking on by default, `EXTRA_MORE` adds flags.

**Thinking is off by default.** The model thinks by default (effort xhigh). Our commander caps a reply at 400
tokens and forces one JSON object, so thinking would use up the budget. A client can turn it on per request
with `"chat_template_kwargs": {"enable_thinking": true}`; any reasoning text goes to `reasoning_content`, not
`content`. William's docs do not say which mode HexaShell uses; match his launch command when it arrives.
Recommended non-thinking sampling (model card) is temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5;
our commander uses greedy (temperature 0, seed 0) for repeatability.

### How to launch

```
cd $PROJ/apollo-lab/rua-harness
squeue -u ak3288 -t R -O tres-per-job:40      # sum the GPUs first: the project cap is 8 at once
sbatch --time=04:00:00 policy/slurm/vlm_server_flash.sbatch           # size --time to the batch
cat $PROJ/apollo-lab/runs/vlm_server_flash.txt                        # host:port, url, job, model, end time
```

Smoke test (one tool-call request, one structured-output request, one 800-token decode, then ONE OpenDrawer
commander episode, all inside the server job, which then stops):
`CLIENT_CMD="bash $PROJ/apollo-lab/rua-harness/scripts/flash_smoke_client.sh" sbatch --time=01:00:00 policy/slurm/vlm_server_flash.sbatch`.
Output: `logs/vlm_flash_<job>.out`, `runs/vlm_smoke_flash_<job>.json`, `runs/vlm_commander/flash_smoke_<job>.csv`.

### Pointing clients at it

- Our commander: `python -m policy.commander.open_model --url $(sed -n 2p runs/vlm_server_flash.txt | cut -d' ' -f2) --model-id Qwen/Qwen3.8-Flash-Next-FP8 ...`
  (served name is `vlm`, the default `--model`), or `TAG=flash` for `policy/slurm/vlm_eval_array.sbatch`.
  Note: the 0-to-1000 point convention in the system prompt was written for Qwen3-VL; check the Flash-Next point
  errors in `final.json` before trusting them.
- HexaShell (or any OpenAI-compatible client): base URL `http://<host>:18410/v1`, model `vlm`, any API key
  string. Tool calls come back as OpenAI `tool_calls` (parser `qwen3_coder`).

### Measured


## Sharing Yale's endpoint (rate limits, Nov 29)
Yale's hosted Flash-Next (`module load ycrc-llm`) is shared with William's HexaShell baseline. 40 of our jobs at once got HTTP 429 (Too Many Requests) on 29 to 46% of episodes, which voided the first robustness ablation. Two rules now hold for every client:

1. **Backoff, never a result.** `open_model.Chat` retries HTTP 429, 5xx, timeouts and connection errors with exponential backoff and full jitter: wait `uniform(0.5, 1) x min(120, 5 x 2^k)` s, each retry printed to stderr (`[chat] ... retry k in s`), up to 50 retries and 600 s of waiting. If the endpoint still fails, Chat raises `LLMUnavailable` and the episode's `agent_status` is `invalid_llm: ...`. Such an episode is not an agent failure: `is_invalid_llm()` (also true for the older `llm_error` label) drops it from summaries, and resume reruns it. Other 4xx errors raise at once. Backoff and slot waits go to `llm_wait_seconds`, are left out of `llm_seconds`, and do not count against the agent's wall-clock limit. CSV columns `llm_retries`, `llm_wait_seconds`.
2. **At most 4 requests in flight across all our jobs.** A lock-directory semaphore on shared storage, `$ROOT/runs/ycrc_slots/slot0..slot3` (`policy/commander/llm_slots.py`). A client takes a slot with `mkdir` (atomic on NFS), writes `owner` (host, pid, job, time), and removes the directory when its request returns. A slot whose owner file is older than 15 min is broken (renamed away, then removed); requests time out at 10 min. Chat holds a slot only while one HTTP request is in flight, so many simulator processes can run while at most 4 requests reach the endpoint.

Job scripts: `source $REPO/policy/slurm/llm_slots.sh` right after `module load ycrc-llm`. It exports `LLM_SLOTS_DIR` and `LLM_SLOTS` (default 4; override per job only with reason) and sets an EXIT trap that removes slots this job still owns. Wired into `robust_agent.sbatch`, `composite_agent_array.sbatch` (composite and full-system runs), `unsure_loop_array.sbatch`, `timed_probe.sh`, `scripts/vlm_strength_client.sh`. Clients we cannot wrap per request (HexaShell) can call `llm_slot_hold` in the job script to hold one slot for the whole job (heartbeat every 60 s); `hexashell_bench_agent_plus_policy.sh` (and its `_cpu` wrapper) does so from Nov 29 evening, one slot per job, so at most 4 HexaShell agent jobs run at once and the rest wait. William's baseline does not use the slots yet (draft request in docs/for_william.md, item 6). Check who holds slots: `cat $ROOT/runs/ycrc_slots/slot*/owner`.

## Agent strength (Nov 29)

Question: how much of the format result survives when the commander gets weaker or stronger. Same commander
(`open_model.py`, same system prompt, up to 6 calls, last 2 image sets in context), same seeds, three open models.

| agent | where | settings |
|---|---|---|
| Qwen3-VL-8B-Instruct (weak point) | our vLLM 0.11, 1 GPU (`gpu`), bf16 | structured output (JSON schema), greedy, max 400 tokens |
| Qwen3-VL-32B-Instruct | our vLLM 0.11, 1 x H100 (`gpu_h100`), bf16, at most 6 images per prompt, 16 sequences, util 0.95 | same as 8B |
| Qwen3.8-Flash-Next (main commander) | Yale's hosted endpoint, `module load ycrc-llm` (free) | reasoning_effort high (as William's HexaShell runs), no structured output (JSON parsed from the reply text), max 8000 tokens, 3 retries on 5xx |

Checkpoints (all 20k, seed 0): `fs_mse_sentence`, `fsc_points_2d_p2` (test-time labels, large mark on all cameras),
`tw_points_2d` (twin-trained), plus `--snap` on both points checkpoints. 3 smoke tasks, 20 episodes each, seeds
1000-1019. Batch: `scripts/vlm_strength_client.sh` (all units as a pool of P processes; inside the server job for
the self-hosted models, as a `day` job for ycrc). Table: `python scripts/vlm_strength_summary.py`.

Launch (as run on Nov 29):
```
CLIENT_CMD="AGENT=qwen3vl8b MODEL_ID=Qwen/Qwen3-VL-8B-Instruct P=12 bash $REPO/scripts/vlm_strength_client.sh" TAG=8bstr PORT=18402 \
  sbatch -p gpu --gpus=1 -c 28 --mem=160G --time=05:00:00 policy/slurm/vlm_server.sbatch
CLIENT_CMD="AGENT=qwen3vl32b MODEL_ID=Qwen/Qwen3-VL-32B-Instruct P=12 bash $REPO/scripts/vlm_strength_client.sh" TAG=32b PORT=18401 \
  MODEL=Qwen/Qwen3-VL-32B-Instruct MM_LIMIT='{"image": 6}' GPU_UTIL=0.95 EXTRA="--max-num-seqs 16" \
  sbatch -p gpu_h100 --gpus=1 -c 28 --mem=200G --time=06:00:00 policy/slurm/vlm_server.sbatch
ENDPOINT=ycrc AGENT=flashycrc P=16 ARGS="--reasoning-effort high --no-schema --max-tokens 8000 --retries 3 --wall-limit 2400" \
  sbatch -p day -c 32 --mem=192G --time=16:00:00 --wrap "bash scripts/vlm_strength_client.sh"
```
Inside a GPU job the policy runs on CPU (`CUDA_VISIBLE_DEVICES=` with `MUJOCO_EGL_DEVICE_ID=0`; an empty
CUDA_VISIBLE_DEVICES alone breaks robosuite's EGL device choice).

### Results

Run Nov 29, 05:04 to 08:45. 900 episodes (3 agents x 5 rows x 3 tasks x 20 seeds, 1000-1019). Code commits 407d3a2 /
132f3d8 and later (open_model.py options only; the malformed-ref fix touched 12 Flash pick-place episodes, rerun).
"perfect cmds" is the same checkpoint with simulator commands on the same seeds (policy_only CSVs; sentence and tw
from Nov 27/28, p2 20k from Nov 29). Grasp error is the first command's lifted grasp point to the true part (grading
only); on snap rows it is measured after the snap, so it reads 0 there. One training seed per checkpoint.

| agent | checkpoint | PickPlace | Drawer | Microwave | total [95% CI] | perfect cmds | grasp err cm (median) | LLM calls | in tok | out tok | s/episode | statuses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3vl8b | fs_mse_sentence_20000 | 5/20 | 2/20 | 2/20 | 9/60 (15%) [8, 26] | 27/60 | 15.2 (n=60) | 1.9 | 3434 | 215 | 152 | done 12, max_calls 4, out_of_time 44 |
| qwen3vl32b | fs_mse_sentence_20000 | 5/20 | 1/20 | 2/20 | 8/60 (13%) [7, 24] | 27/60 | 17.7 (n=58) | 1.3 | 1932 | 111 | 198 | done 6, max_calls 2, out_of_time 52 |
| flashycrc | fs_mse_sentence_20000 | 6/20 | 1/20 | 2/20 | 9/60 (15%) [8, 26] | 27/60 | 14.8 (n=59) | 1.3 | 2022 | 278 | 149 | done 8, max_calls 1, out_of_time 51 |
| qwen3vl8b | fsc_points_2d_p2_20000 | 0/20 | 5/20 | 2/20 | 7/60 (12%) [6, 22] | 37/60 | 15.3 (n=60) | 1.6 | 2811 | 182 | 156 | done 14, out_of_time 46 |
| qwen3vl32b | fsc_points_2d_p2_20000 | 0/20 | 4/20 | 2/20 | 6/60 (10%) [5, 20] | 37/60 | 17.7 (n=58) | 1.1 | 1513 | 98 | 209 | done 6, out_of_time 54 |
| flashycrc | fsc_points_2d_p2_20000 | 5/20 | 4/20 | 5/20 | 14/60 (23%) [14, 35] | 37/60 | 14.2 (n=58) | 1.5 | 2455 | 339 | 142 | done 14, out_of_time 46 |
| qwen3vl8b | fsc_points_2d_p2_20000_snap | 7/20 | 12/20 | 3/20 | 22/60 (37%) [26, 49] | 37/60 | 0.0 (n=60) | 2.1 | 4090 | 232 | 125 | done 24, max_calls 6, out_of_time 30 |
| qwen3vl32b | fsc_points_2d_p2_20000_snap | 6/20 | 11/20 | 3/20 | 20/60 (33%) [23, 46] | 37/60 | 0.0 (n=58) | 1.6 | 2717 | 134 | 172 | done 16, max_calls 4, out_of_time 40 |
| flashycrc | fsc_points_2d_p2_20000_snap | 11/20 | 11/20 | 3/20 | 25/60 (42%) [30, 54] | 37/60 | 0.0 (n=59) | 1.9 | 3552 | 480 | 122 | done 18, max_calls 7, out_of_time 35 |
| qwen3vl8b | tw_points_2d_20000 | 0/20 | 4/20 | 5/20 | 9/60 (15%) [8, 26] | 26/60 | 15.2 (n=60) | 1.7 | 2926 | 186 | 155 | done 16, out_of_time 44 |
| qwen3vl32b | tw_points_2d_20000 | 0/20 | 2/20 | 7/20 | 9/60 (15%) [8, 26] | 26/60 | 17.7 (n=58) | 1.2 | 1877 | 112 | 200 | done 8, max_calls 1, out_of_time 51 |
| flashycrc | tw_points_2d_20000 | 3/20 | 5/20 | 6/20 | 14/60 (23%) [14, 35] | 26/60 | 14.5 (n=59) | 1.8 | 3121 | 495 | 151 | done 8, max_calls 6, out_of_time 46 |
| qwen3vl8b | tw_points_2d_20000_snap | 3/20 | 6/20 | 5/20 | 14/60 (23%) [14, 35] | 26/60 | 0.0 (n=60) | 1.8 | 3148 | 197 | 145 | done 16, max_calls 2, out_of_time 42 |
| qwen3vl32b | tw_points_2d_20000_snap | 5/20 | 6/20 | 5/20 | 16/60 (27%) [17, 39] | 26/60 | 0.0 (n=58) | 1.6 | 2615 | 134 | 180 | done 12, max_calls 4, out_of_time 44 |
| flashycrc | tw_points_2d_20000_snap | 6/20 | 6/20 | 7/20 | 19/60 (32%) [21, 44] | 26/60 | 0.0 (n=59) | 2.1 | 3981 | 673 | 139 | done 10, max_calls 9, out_of_time 41 |

Pooled over both points checkpoints (120 episodes per agent; sentence 60):

| agent | sentence | points, agent's point | points + snap | median grasp error (first command, 3 tasks) | within 10 cm | snap picked the true part | LLM s / episode |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B | 9/60 (15%) | 16/120 (13%) | 36/120 (30%) | 15.3 cm (PickPlace 15.2, Drawer 16.6, Microwave 11.1) | 21% | 120/190 | 5.5 |
| Qwen3-VL-32B | 8/60 (13%) | 15/120 (13%) | 36/120 (30%) | 17.7 cm (12.9, 23.4, 18.2) | 13% | 101/154 | 3.5 |
| Qwen3.8-Flash-Next (ycrc, reasoning high) | 9/60 (15%) | 28/120 (23%) | 44/120 (37%) | 14.4 cm (8.5, 15.7, 15.8) | 27% | 132/196 | 2.9 |

What this says (one training seed, n=60 per row, intervals overlap unless stated):
- **Pointing is the bottleneck at every strength tried.** No model points within 10 cm more than 27% of the time; the
  medians sit at 14 to 18 cm, beyond the points policy's capture radius. 32B points worse than 8B (drawer 23 cm). Only
  Flash-Next improves, and only on pick-place objects (8.5 cm median, 55% within 10 cm), which is where its points
  rows gain (p2 pick-place 5/20 against 0/20 for both Qwen3-VL models).
- **The snap closes most of the gap, whichever agent.** p2 + snap: 22, 20, 25 of 60 against 37/60 with perfect
  commands; with the agent's own points 7, 6, 14 of 60. Snap rows are an upper bound for a perception-based snapper
  (candidates from simulator state). The snap still picks the wrong part in about a third of commands (wrong name or
  wrong point to start from).
- **The sentence row does not move with agent strength** (9, 8, 9 of 60 against 27/60 perfect). Every agent writes
  "right/left drawer handle" (training says "drawer") and "start button"; drawer sentence success is 1 to 2 of 20 for all
  three. That is the wording failure from Nov 28, unchanged by model size.
- Cost per episode is small for all three (1.1 to 2.1 calls, 1.5k to 4k input tokens, 3 to 6 LLM seconds); the
  2 to 3.5 minute episodes are simulator and policy time on CPU. Most episodes end "out_of_time": the model sends one
  command, the skill uses all the robot time.
- Setup differences to keep in mind: Flash-Next ran without structured output (its JSON parsed from text) and with
  reasoning; the Qwen3-VL rows used vLLM's JSON schema and no reasoning. Flash-Next sent malformed commands in 3 pick-place episodes (a bare
  string for "target"); before the fix they crashed the episode, now they are refused and cost a call.

Incidents: the first 32B job (35035877) died of CUDA OOM because client renderers used NVIDIA EGL on the server's GPU
(fixed: software EGL in GPU jobs). The 8B sentence shard CSVs were overwritten by pilot copies through a Mac-to-cluster
rsync; rows were rebuilt from the intact episode folders (`runs/vlm_commander/qwen3vl8b_fs_mse_sentence_20000`). The ycrc
endpoint was down ("upstream unavailable") from at least 03:51 to 07:25; the Flash job polled and started at 07:30.

## Full system (Nov 29)

Question: what the whole system gives when every piece is in: Flash-Next writes the command, run_skill puts its
words on the training vocabulary (`--canonicalize`), and, for points checkpoints, the pointing model gives the
points from the canonical names (`--pointer pointer_v1`). Same commander, agent settings, tasks and seeds as the
agent-strength batch (Flash-Next via ycrc-llm, reasoning_effort high, no structured output, max 8000 tokens; 3 smoke
tasks x 20 seeds, 1000-1019; 20k checkpoints, seed 0), plus `fs_mse_points_2d` 20k (the checkpoint the pointer test used).

What `--canonicalize` does (`policy/hexashell_tool/canon.py`, applied in `Episode.run_skill` before the text is built
and before the pointing model reads the names): object and target names go to the task's training words
(`canonicalize_command`; for pick objects the candidates are the scene's object category list from the episode
metadata, words only, as in the Nov 28 fix (b)); a missing pick-place source becomes the task's ("counter"); a
direction the task's training text never has is dropped ("press ... direction on" for the microwave button). Skill
and points stay the agent's. Sentence checkpoints get a sentence built like RoboCasa's instructions: the agent's
left/right is kept for the drawer ("left drawer handle" -> "Open the left drawer."), the microwave gets "Press the
start button on the microwave.", pick-place is to_sentence of the canonical command ("Pick the bread from the counter
and place it in the cabinet."). In this batch every sentence-checkpoint first command was one of those three forms.

Run: job 35051423 (scavenge, 48 CPUs, 24 episode processes, policy and pointer on CPU, 09:15 to 10:15), code 3d042fa,
540 episodes, 0 LLM errors. Launch:
```
C=$PROJ/checkpoints
CONFIGS="$C/fs_mse_sentence/ckpt_0020000.pt:canon $C/fs_mse_points_2d/ckpt_0020000.pt:canon:ptr \
  $C/fsc_points_2d_p2/ckpt_0020000.pt:canon:ptr $C/tw_points_2d/ckpt_0020000.pt:canon:ptr \
  $C/fs_mse_points_2d/ckpt_0020000.pt:canon $C/fsc_points_2d_p2/ckpt_0020000.pt:canon $C/tw_points_2d/ckpt_0020000.pt:canon \
  $C/fs_mse_points_2d/ckpt_0020000.pt $C/fs_mse_points_2d/ckpt_0020000.pt:snap" \
ENDPOINT=ycrc AGENT=flashycrc P=24 ARGS="--reasoning-effort high --no-schema --max-tokens 8000 --retries 3 --wall-limit 2400" \
  sbatch -p scavenge --requeue -c 48 --mem=360G --time=12:00:00 --wrap "bash scripts/vlm_strength_client.sh"
```
Table: `python scripts/vlm_strength_summary.py --agents flashycrc --full`. The "as written" and "+ snap" rows for
sentence, p2 and tw are the agent-strength batch (same seeds, code 031f3e0); the fs_mse_points_2d as-written and
snap rows are new in this batch.

### Results

| checkpoint | condition | PickPlace | Drawer | Microwave | total [95% CI] | perfect cmds | grasp err cm (median, first cmd) | LLM calls | in tok | out tok | LLM s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fs_mse_sentence | as written | 6/20 | 1/20 | 2/20 | 9/60 (15%) [8, 26] | 27/60 | (14.8, unused) | 1.3 | 2022 | 278 | 2.1 | 149 |
| fs_mse_sentence | **canonical words** | 7/20 | 8/20 | 12/20 | **27/60 (45%) [33, 58]** | 27/60 | (13.6, unused) | 2.1 | 4073 | 642 | 7.3 | 129 |
| fs_mse_points_2d | as written | 2/20 | 1/20 | 11/20 | 14/60 (23%) [14, 35] | 32/60 | 15.2 | 2.0 | 3795 | 630 | 7.9 | 151 |
| fs_mse_points_2d | + snap | 4/20 | 2/20 | 13/20 | 19/60 (32%) [21, 44] | 32/60 | 0.0 | 2.2 | 4366 | 639 | 9.2 | 141 |
| fs_mse_points_2d | canonical words | 5/20 | 11/20 | 15/20 | 31/60 (52%) [39, 64] | 32/60 | 14.5 | 2.6 | 5097 | 772 | 10.0 | 123 |
| fs_mse_points_2d | **canonical words + pointer** | 7/20 | 10/20 | 13/20 | **30/60 (50%) [38, 62]** | 32/60 (perfect words + pointer 31/60) | 1.8 | 2.4 | 4526 | 698 | 8.3 | 126 |
| fsc_points_2d_p2 | as written | 5/20 | 4/20 | 5/20 | 14/60 (23%) [14, 35] | 37/60 | 14.2 | 1.5 | 2455 | 339 | 2.1 | 142 |
| fsc_points_2d_p2 | + snap | 11/20 | 11/20 | 3/20 | 25/60 (42%) [30, 54] | 37/60 | 0.0 | 1.9 | 3552 | 480 | 2.9 | 122 |
| fsc_points_2d_p2 | canonical words | 5/20 | 5/20 | 8/20 | 18/60 (30%) [20, 43] | 37/60 | 14.2 | 1.7 | 3080 | 443 | 5.4 | 144 |
| fsc_points_2d_p2 | **canonical words + pointer** | 12/20 | 11/20 | 12/20 | **35/60 (58%) [46, 70]** | 37/60 | 1.8 | 2.4 | 4585 | 600 | 6.8 | 110 |
| tw_points_2d | as written | 3/20 | 5/20 | 6/20 | 14/60 (23%) [14, 35] | 26/60 | 14.5 | 1.8 | 3121 | 495 | 3.1 | 151 |
| tw_points_2d | + snap | 6/20 | 6/20 | 7/20 | 19/60 (32%) [21, 44] | 26/60 | 0.0 | 2.1 | 3981 | 673 | 4.4 | 139 |
| tw_points_2d | canonical words | 3/20 | 5/20 | 6/20 | 14/60 (23%) [14, 35] | 26/60 | 14.4 | 1.5 | 2531 | 353 | 4.1 | 145 |
| tw_points_2d | **canonical words + pointer** | 5/20 | 7/20 | 11/20 | **23/60 (38%) [27, 51]** | 26/60 | 1.6 | 2.4 | 4595 | 714 | 8.6 | 136 |

LLM s = mean LLM seconds per episode. Wall s includes the
simulator and policy on CPU. "perfect cmds" is the same checkpoint with simulator commands on seeds 1000-1019. Grasp
error is grading only.

What this says (one training seed, n=60 per row, intervals about +-12 points):
- **The full system reaches perfect-command success on every checkpoint.** Canonical words + pointer: 30/60 vs 32
  (fs_mse_points_2d), 35 vs 37 (p2), 23 vs 26 (tw); canonical sentence 27 vs 27. With the agent's own words and points
  the same checkpoints give 9 to 14 of 60.
- **Words fix the sentence and the dot-tolerant checkpoint; the pointer fixes the dot-reliant ones.** The sentence
  goes 9 -> 27 with canonical words alone (drawer 1 -> 8, microwave 2 -> 12). fs_mse_points_2d goes 14 -> 31 with
  canonical words alone, and the pointer adds nothing there (30): this checkpoint is flat to 10 cm of point error
  (err10cm sweep 73/150 vs 84) and Flash-Next's drawer and microwave points, 14 to 15 cm from the handle or button,
  still land on the right fixture (drawer 10/18 successes with first point over 10 cm). p2 and tw do not move with
  words alone (14 -> 18, 14 -> 14) and jump with the pointer (35, 23).
- **The pointer beats the snap** on every points checkpoint (p2 35 vs 25, tw 23 vs 19, fs_mse 30 vs 19), and it uses
  images and words only, where the snap reads simulator candidates. Its median grasp error is 1.6 to 1.8 cm (every
  first command within 10 cm on the microwave, 18/20 on drawers, 15 to 16/20 on pick-place). Its cabinet place points
  are far off (35 to 85 cm in the first episodes; the cabinet interior is above the left view), and pick-place still
  succeeds 7 to 12/20, so the place point matters less than the grasp point here.
- Cost: 2.1 to 2.6 LLM calls, 4 to 5k input and 0.6 to 0.8k output tokens, 7 to 10 LLM seconds per episode (the
  agent-strength batch's rows took 2 to 4 s; this batch has slightly more calls per episode, and the per-call time also
  rose, likely endpoint load, not checked). Free endpoint, $0.
- Not run: a second training seed; the pointer without canonicalization; the other two agents (Qwen3-VL-8B/32B) with
  this pipeline; agent alone (HexaShell without run_skill) on these seeds.
