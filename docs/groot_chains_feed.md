# How the T8c chain run fed GR00T N1.5 its steps (written Dec 20, from code at 69180474 and the job script)

Run: job 37924803, `policy/slurm/groot_chains.sbatch`, NOTE groot_n15_chains, results in
`results/parts/ladder_groot_n15_chains/`. Checkpoint `gr00t_n15_target_only_atomic_seen` (our RoboCasa fine-tune).

1. Commander: scripted, not an LLM. `policy/ladder.py --mode gated_home_base_oracle2`. The chain's steps and their
   order are fixed by `ladder.build_chain` (cab: open the door cabinet, pick-place counter to cabinet, open drawer;
   fix and sink likewise).
2. What GR00T reads per step: one plain sentence, set once at the start of the step by `ladder.set_step` ->
   `GrootRunner.set_task(task, sentence)`. The sentences are the ladder's own: `door_sentence(fixture)`,
   `drawer_sentence(env, obs, fixture)`, "Turn on the sink faucet.", and the base env's own `lang` for its
   pick-place step. No points, no targets: `GrootRunner.set_task` raises if any command option is passed.
   The whole-chain instruction is never shown to GR00T. `set_task` ignores the task name: GR00T uses one set of
   statistics for all tasks. Our policies use it to pick the statistics that scale state and actions, so they get the
   name of the step's task as well as its command.
3. When the next step starts: gated. A step ends the moment its simulator check passes (`run_segment`, gated=True)
   or its budget runs out; a failed step ends the chain. This check is an ORACLE done signal (simulator ground
   truth), so the T8c row is "GR00T with oracle step order and oracle step end", the same rule as our 3D tuck rows
   it is paired with.
4. Between steps: the paper seam rule (oracle2 base): arm homed, tucked (RUA_DRIVE_TUCK -0.10,0,-0.25), base driven
   to the next fixture's start offset from the fixture's simulator pose (`ladder_starts_v2.json`), arm homed again.
   Seam steps count against the next step's budget. Between steps this
   scripted drive moves the base; within a step GR00T's own base commands are executed.
5. Action use: GR00T returns a 16-step chunk; all 16 are executed (`--execute 16`), ours execute 8. Noise is seeded
   per chain seed and call count (`SeedSequence([episode_seed, calls])`), so shards do not change results.

So T8c measures GR00T as a per-step executor inside our scripted, oracle-gated chain. It does not measure GR00T
planning a chain. That is row (b) of the system table (GR00T alone, given the whole chain instruction once,
`full_system_robocasa.py alone --groot`), and the agent-driven version is row (a) (`episode --groot`).
