# Documentation

## Setup and data
- [reproduce.md](reproduce.md): rebuilding the environments and rerunning the policy results, on a Mac and on Slurm.
- [cluster_notes.md](cluster_notes.md): running on the cluster's preemptible partition.
- [dataset_notes.md](dataset_notes.md): the RoboCasa target-split human demos (LeRobot format).
- [rerender_notes.md](rerender_notes.md): re-rendering demos with depth for the point-map formats.
- [geometry_notes.md](geometry_notes.md): RoboCasa cameras, depth and pixel-to-3D conversion.
- [quantile_comparison.txt](quantile_comparison.txt): action normalization statistics, ours against the shipped ones.

## Policy and command formats
- [labels_notes.md](labels_notes.md): hindsight command labels (grasp and place points from the demos).
- [how_formats_enter_the_model.md](how_formats_enter_the_model.md): how each command format reaches the network (file and function names), and `scripts/reproduce_row.py`.
- [pointing_model.md](pointing_model.md): the model that turns a sentence and images into 3D points.
- [twin_data.md](twin_data.md): twin-distractor scenes, where only the point identifies the target.
- [heldout_split.md](heldout_split.md): the held-out object split.
- [varied_starts.md](varied_starts.md): training from varied start states.
- [meanflow_finding.md](meanflow_finding.md): why DEM's MeanFlow head did not train at first, and what fixed it.
- [diffusion_policy.md](diffusion_policy.md): the Diffusion Policy baseline.
- [libero.md](libero.md): LIBERO as a second benchmark.
- [sim_to_real.md](sim_to_real.md): what a real-robot deployment needs (depth noise, calibration).

## Evaluation
- [protocols.md](protocols.md): our evaluation protocol against DEM's and RoboCasa365's.
- [testsets.md](testsets.md): test sets and the scripted baseline.
- [timed_eval.md](timed_eval.md): tasks completed per minute.
- [experiment_registry.md](experiment_registry.md): training runs and their configurations.
- [paper_tables.md](paper_tables.md): the paper's tables with counts and intervals.

## Agent and system
- [agent_port_spec.md](agent_port_spec.md): HexaShell on RoboCasa, the agent side.
- [hexashell_robocasa_notes.md](hexashell_robocasa_notes.md): how HexaShell's RoboCasa port works and where `run_skill` fits.
- [hexashell_changes.md](hexashell_changes.md): every change made to the original HexaShell.
- [hexashell_target_check.md](hexashell_target_check.md): HexaShell's scenes against our evaluation's.
- [hexashell_agent_alone_failures.md](hexashell_agent_alone_failures.md): why the agent alone fails.
- [system_benchmark.md](system_benchmark.md): agent alone, policy alone, agent plus policy.
- [vlm_commander.md](vlm_commander.md): an open vision-language model as the commander.
- [sam3_service.md](sam3_service.md): the SAM 3 segmentation service used for test-time masking.
- [composite_failures.md](composite_failures.md): why multi-step composite episodes fail.
- [simlib.md](simlib.md): the shared simulator library.

## Related work
- [related_notes.md](related_notes.md): notes on related papers.
- [rpent_notes.md](rpent_notes.md): RPent (Harness VLA) as a baseline.
