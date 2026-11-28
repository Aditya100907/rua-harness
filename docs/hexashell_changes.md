# Changes from HexaShell

Baseline: [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) commit `0a2099b227019e15fe2f86cce88aeb0d0d31abe0` (main on 27 Nov 2026, 6:41 AM America/New_York).

The baseline job in `slurm/baseline.sh` does not apply a patch. It runs that checkout as William has it on Bouchet.

## This change

1. **Baseline job and CSV.** `slurm/baseline.sh` and `scripts/records_to_csv.py` are new files for Bouchet. They are not edits to HexaShell. Seeds are 1000–1009, one episode at a time, split `pretrain`, model `Qwen3.8-Flash-Next`, GPU A40. `seconds` is HexaShell's wall-clock field. `llm_calls` is the turn count. Token columns are `tokens.prompt` and `tokens.completion`. `cost_usd` is 0 because the Yale endpoint does not bill. `episode` is `seed - 1000`, so seed 1000 is episode 0, matching the policy CSVs.

2. **`run_skill` stub, not applied on the baseline.** `patches/run_skill_stub.patch` plus `patches/add_run_skill_prompt.sh`. Switch is `HEXASHELL_RUN_SKILL=1`, read at import. Unset, the call is not public and the prompt variant is unused, so the original `prompts/robocasa/03_api.md` is what the model reads. The added prompt file is `03_api.runskill.md`.

   Signature the model calls: `robot.run_skill(instruction, max_steps)`. Optional keywords `skill`, `object`, `target`, `source`, `direction`, and `max_seconds` are accepted and ignored by the stub, so a later DEM command format can use them without a new method. The stub holds still through `Robot.wait`, so the steps count against the horizon. It returns a `Skill` line, wall-clock seconds, and new left, right, and wrist pictures. `Server.op_run_skill` is the function to replace when DEM weights exist.

   Done signal: DEM has none. The stub stops at `max_steps`, or earlier when the episode ends. A stop caused by the checker is printed as "stopped before its time limit". The word success is not in that line.

## Planned

1. **RoboCasa commit.** HexaShell vendors `robocasa/robocasa` `b4684e6ee37d377cc392e98302a6b916d588b415` and patches it with `scripts/patch_third_party.py` (asset root, temp object XML, relaxed MuJoCo/numpy asserts, deterministic counter-geom order). DEM's comparison uses `425684d332f135f5b30a40b321f52d15a0fe9250`, which is 16 commits ahead and 0 behind. Reason: both systems must simulate the same tree. The patch may not apply cleanly; that rework belongs in this file when it happens. The Bouchet checkout William is running is still `b4684e6`. The baseline does not move it.

2. **Wall-clock with LLM time.** The paper pauses the simulator while the model thinks and scores the benchmark's step budget. We still do that for the step budget, and we also log real seconds, call count, and tokens. Reason: the claim is speed, not only success. The CSV reads the `seconds` field HexaShell already writes, which is that wall clock.

## Not a change

Using the existing `hexashell/benches/robocasa/` adapter instead of a new `EpisodeAPI` class. That adapter is upstream. Rewriting it would be the deviation.

Model, reasoning effort, skills flag, and image window are the values already in `config/benches.yml` (`gpt-6-astra` replaced only by the environment variable `HEXASHELL_MODEL=Qwen3.8-Flash-Next` for this run). `reasoning_effort` stays `high`. `skills` stays false.
