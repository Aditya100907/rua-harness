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
