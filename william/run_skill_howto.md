# Plugging the trained policy into HexaShell: `robot.run_skill`

The policy becomes one more robot call inside HexaShell's Python cell. HexaShell's simulator server (its own
Python 3.12 venv, no torch) asks our policy service (our `dem` env) for action chunks over a Unix socket.

## Files
- `policy/hexashell_tool/tool.py`: the `run_skill` call the model sees (arguments, result object). Spec: `policy/hexashell_tool/interface.md`.
- `policy/hexashell_tool/service.py`: the policy service (checkpoint behind a socket). `casa.py`: the client loop inside HexaShell's RoboCasa server. `wire.py`: message format.
- `setup/patches/hexashell_run_skill.patch` (+ `apply_hexashell_run_skill.sh`): the HexaShell edit that adds the call. Every change to HexaShell is listed in `docs/hexashell_changes.md`, section 2.
- Tests: `tests/test_hexashell_tool.py`, `tests/test_hexashell_bridge.py`.
- A working job that does all of the below: `policy/slurm/hexashell_bench_agent_plus_policy.sh` (GPU) and `..._cpu.sh` (CPU, SAM 3 on CPU).

## Steps (RoboCasa)
1. Patch a HexaShell checkout: `bash setup/patches/apply_hexashell_run_skill.sh /path/to/HexaShell` (applies the target-split patch first; idempotent).
2. Start the policy service in the `dem` env:
   `python -m policy.hexashell_tool.service --ckpt CKPT --socket /tmp/rua_policy_$USER.sock --device cpu`
   CKPT: a sentence policy (`fs_mse_sentence_all18/ckpt_0300000.pt`) or a 3D-point policy (`fsc_points_3d_dist_all18/ckpt_0150000.pt`); paths in `docs/for_william.md`.
3. Export `RUA_POLICY_SOCKET=/tmp/rua_policy_$USER.sock` and `RUA_HARNESS=<this repo>` for HexaShell's simulator server. With the socket set, the prompt switches to `03_api.skill.md` and `robot.run_skill` is public.
4. Run HexaShell as usual. The model calls e.g. `robot.run_skill("open", object={"name": "drawer", "camera": "left", "uv": (72, 212)}, max_seconds=10)`; the point is lifted to 3D with HexaShell's own depth (`spot`). A sentence checkpoint ignores the point; a 3D checkpoint needs it.
5. Optional: `RUA_SKILL_HOME=1` homes the arm to a demo-like start pose before the policy's first chunk (off-path hand-offs cost about 30 points otherwise; `docs/hexashell_changes.md` 2e).

Check that it is wired right: scripted `run_skill` through HexaShell reproduced our own eval exactly (OpenDrawer seeds 1000-1009, 9/10 both, same steps), `results/2026-11-28_hexashell_scripted_run_skill_OpenDrawer_f64.csv`.

## LIBERO / LIBERO-PRO
There is no LIBERO bridge in HexaShell yet. The LIBERO policy's interface is `policy.libero.eval.LiberoPolicyRunner`:
`set_task(task_key, instruction)`, then `act(obs) -> [16, 7]` raw actions (execute the first 8), with the 3D target
set through `set_points(text, grasp_xyz, place_xyz)` in the robot base frame (`policy.libero.prims.base_pose / to_base`).
Checkpoints: `libero_pilot_A_mse` (13 LIBERO-90 tasks), `libero_pro_A_mse` (the 3 LIBERO-PRO swap base tasks). The
LIBERO-PRO scene loader we use to match HexaShell's scenes exactly is `policy.libero.eval.pro_reset` (seed protocol
and fixture positions as in HexaShell's LiberoSim; matched to 0.0 cm, `policy/libero/pro_simcheck.py`).
