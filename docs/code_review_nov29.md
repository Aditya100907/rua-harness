# Code review, Nov 29 (changes on command-format-study since Nov 28 12:00)

Scope: `git log --since="2026-11-28 12:00"` on this branch. I read the code paths for eval normalization and
cameras, sentence_spatial, twin eval, depth noise, points_3d_dist, points_2d marks on all cameras, split v2
(`policy/heldout.py`), the watcher (GPU counting, pools, twin, gen and held-out scoring, skip conditions),
the composite progress checks, eval sharding and merging, the code_commit column and the paper-table parser.
Tests: `PYTHONPATH=. python -m pytest -q tests` passes (dem env) before and after the fixes.
Not covered: the HexaShell patch and bench scripts beyond their CSV output, the commander server and the
open-model client (other helpers were editing them).

## Findings

| # | Where | Bug | Results affected | Status |
|---|---|---|---|---|
| 1 | `policy/twin_data.py` `twin_position` | `mj_name2id` returns -1 when the scene has no twin, and `body_xpos[-1]` quietly returned the last body's position. The sentence_spatial branch of `PolicyRunner.set_task` (`policy/eval.py`) relies on an exception to fall back to the plain sentence in stock scenes. It got a position instead, so stock scenes received a spatial word that training never used for stock demos (`CommandDataset` adds one only in twin scenes). Seen in the CSVs: "Pick the right coffee cup from the counter ..." and "Press the start button on the microwave (the right one)." OpenDrawer has no `obj` body and was not affected. | Every stock PickPlaceCounterToCabinet and TurnOnMicrowave score of `tw_sentence_spatial`, `_seed1`, `_seed2` (24 files, listed below), and the sentence_spatial rows of `results/tables.md`, which pool them. The twin-scene scores (`*_twinL3_*`, `*_twinpoint_*`, `*_twinswap_*`) are not affected. Neither is the journal table at `docs/research_journal.md` line 251, which uses twin scenes only. | **Fixed** in 174e281: `twin_position` raises KeyError when there is no twin. Test: `tests/test_twin_data.py::test_twin_position_raises_without_twin`. The 24 stock evaluations need to be rerun. |
| 2 | `policy/paths.py` `code_commit` + `scripts/sync_bouchet.sh` | `code_commit` prefers the `COMMIT` file over git. The sync script writes `COMMIT` in the Mac checkout and never deletes it. Every run on the Mac after Nov 28 14:10 therefore recorded the last synced commit (with no `-dirty` flag), not HEAD. When checked, the file said `d0bc82c` while HEAD was `891fdd1`. | The `code_commit` column of any CSV written on the Mac since Nov 28 14:10. Cluster runs are fine: their `COMMIT` is rewritten at every sync. Success numbers are not affected. | **Fixed** in c9081a8: the sync script removes the local `COMMIT` when it exits. The stale file is deleted. |
| 3 | `policy/eval.py`, `command_mode` (the `{"sentence": smode, ...}` line) | For sentence checkpoints, `command_mode` is always `sentence`. That includes the no-command (`--drop all`) and blank-image (`--blank-images`) controls, so the column cannot tell a control from a normal run. Only the file name can (`_no_command_`, `_blank_images_`). | Sentence-checkpoint control CSVs from `sweep_array.sbatch` (`*_no_command_*`, `*_blank_images_*` of sentence runs). The tables group by file name, so their numbers are correct. Anything that groups by `command_mode` would merge the controls into the main score. | **Not fixed**: another helper was editing these exact lines at the time. Suggested fix: append `_no_command` when `args.drop == "all"` and `_blank_images` when `args.blank_images` to `smode`. |
| 4 | `policy/slurm/watcher.sh`, generalization block (`for mode in err1 ... noname_err3`) | The gen block runs point error 1/3/5 cm, name dropped, and name dropped plus 3 cm on every `gen_*` run, sentence runs included. For the sentence format, `set_task` ignores `--point-error-cm` and `--drop name`, so all five are repeats of the plain held-out run under five condition labels. The instruction still names the object ("Pick the mushroom ..."). | `results/2026-11-29_policy_only_gen_v2_sentence_20000_heldoutval_{err1,err3,err5,noname,noname_err3}_PickPlaceCounterToCabinet.csv` (2, 6, 6, 6, 3 of 35). These are reruns of the plain held-out sentence condition (3/35). Do not read them as "sentence with the name dropped". | **Not fixed**: another helper had uncommitted edits in `watcher.sh`, and every gen run is finished. Suggested fix: run only the plain held-out eval for sentence formats, or make sentence `drop=name` replace the object name with "object" in the instruction. |
| 5 | `scripts/make_paper_tables.py` `pat_ho` | The filename regex ended in `_(\w+)`. It read `heldoutval_noname_err3_<Task>` as tag `noname` with task `err3_<Task>`. It also listed the gen runs' Part N sweep files (`_err1cm_<Task>`, ...) as held-out "seen (seeds)" rows. | The held-out section of `results/paper_tables.md` as generated before the fix. | **Already fixed** by another helper (task now anchored to the task list). I confirmed the old and new parses on all current result files. |
| 6 | `policy/slurm/eval_array.sbatch` retry pass | `want = len(range(s, EPISODES, NPROC))` ignores `--demo-scenes`, which has fewer scenes than EPISODES (for example 35 held-out val scenes with EPISODES=100). Every shard looks short, reruns once, and the job prints `EVAL_INCOMPLETE`. | None: the shard CSV is removed before the rerun, and the merge dedupes by (task, episode). The cost is CPU time and a false alarm in the logs. | Not fixed (cost only). |
| 7 | `policy/variants.py` `CommandDataset` with `--noise-per-episode` | The rng is `default_rng(ti * 1_000_003 + ep)`. The point noise is the same in every epoch, and the same for training seeds 0, 1 and 2. | gen_v2 / tw points_2d seed repeats share the same point-noise draws, so seed-to-seed spread understates the variance from noise. This is a design choice, not wrong data. | Note only. Mixing in `args.seed` would make the seeds independent. |

## Checked and found correct

- Eval stats for virtual tasks (`stats_task`), the checkpoint cameras from config.json in eval and composite, and the depth env for points_3d_dist.
- points_3d_dist: grasp and place points go to the current base frame each step, in eval and in training.
- points_2d `--mark-all-cams`: training projects with the saved camera poses and eval with the live `camera_K`/`camera_T`. Both use the same pixel-centre convention (`+0.5` in `point_map`, `-0.5` in `world_to_pixel`). The mark radius is read from config.json.
- Depth noise: the same `apply_level` path in training (`PointMapStore.point_map`) and eval. Eval is seeded per episode.
- sentence_spatial in twin scenes: train and eval compute the word from the same quantities (target and twin at frame 0, base state at frame 0, category from `object_cfgs`). The twin-point flip is correct.
- Twin `went_to` and the twin-swap rows: they use the target position at reset and the twin's live position.
- Watcher: typed GPU counts (`gpu:a40:1`), the twin / twinswap / held-out / gen re-entry conditions (`vj` and `final` are set before use; the gen `"steps": N` grep matches the indent=1 config), and pool parsing. No GPU job arrays exist, so pending arrays collapsing to one squeue line does not undercount today.
- Split v2 build: train, val and test are disjoint, no banned category is in a training scene (asserted), and the watcher uses `objsplit2_val.json` for runs trained on `objsplit2_*`.
- Composite: the labeler hook sees every step. `per_step` does not use `t`, so the 1-based step index is harmless.
- Eval shards: `range(shard, episodes, nshards)`, seed = seed0 + i, and dedupe by (task, episode) on merge. There is no double counting.

## Affected result files (not edited)

Finding 1, stock-task scores of tw_sentence_spatial (rerun needed):
```
results/2026-11-28_policy_only_tw_sentence_spatial_{5000,10000,15000,20000}_{PickPlaceCounterToCabinet,TurnOnMicrowave}.csv
results/2026-11-28_policy_only_tw_sentence_spatial_seed1_{5000,10000,15000}_{PickPlaceCounterToCabinet,TurnOnMicrowave}.csv
results/2026-11-29_policy_only_tw_sentence_spatial_seed1_20000_{PickPlaceCounterToCabinet,TurnOnMicrowave}.csv
results/2026-11-29_policy_only_tw_sentence_spatial_seed2_{5000,10000,15000,20000}_{PickPlaceCounterToCabinet,TurnOnMicrowave}.csv
results/tables.md (sentence_spatial rows; regenerated by scripts/make_tables.py)
```
Finding 4: the five `gen_v2_sentence_20000_heldoutval_{err1,err3,err5,noname,noname_err3}` files above.
Journal entries: none cite the affected numbers. `docs/research_journal.md` line 251 uses twin scenes only.
