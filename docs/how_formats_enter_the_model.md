# How each command format enters the model

The policy is DEM: a frozen NeoBERT language model (32 tokens), a fine-tuned DINOv3 vision encoder on two
256 x 256 cameras (left agent view and wrist), the 16-number robot state, and an action head that predicts 16
actions and executes 8. We retrain one DEM per command format. Every format reaches the network through one of
three doors only:

1. **The text** given to the frozen language model (`DEM.set_instruction`, or the `text` field of a training
   sample).
2. **The camera images** given to the vision encoder: RGB, RGB with marks drawn on it, or a geometric image built
   from depth.
3. **Extra tokens** appended to the language tokens, one per point or pose (`PointDEM` in `policy/variants.py`).

Everything else (state, action head, loss, data, steps) is the same across formats. The table below says which
door each format uses, then the sections give the code path for training and for evaluation.

| format (`--format`) | text | images | extra tokens | Table |
|---|---|---|---|---|
| `sentence` | RoboCasa's instruction | RGB | none | 1 |
| `kv_text` | structured text: skill, object, target (`label_commands`) | RGB | none | 1 |
| `points_2d` | `kv_text` | RGB with the grasp point (green) and place point (red) drawn as dots | none | 1 |
| `points_3d_rgb` | `kv_text` | RGB | 2 point tokens (grasp, place; base-frame xyz) | 6 |
| `points_3d` | `kv_text` | point map (base-frame xyz as a 3-channel image) | 2 point tokens | 6 |
| `points_3d_dist` (headline "3D") | `kv_text` | per-pixel distance to the grasp point, to the place point, and height | none | 1 |
| `sentence_pm` | the instruction | point map (as `points_3d`) | none | 6 |
| `pose_path` | `kv_text` | RGB | 8 tokens: future gripper poses (xyz + quaternion, base frame) | - |
| primitives (`--primitives-dir`) | `primitive: <name>` | as the base format (`points_3d_dist`) | none | primitives |

## Where the command comes from

- **Training** (hindsight labels). `policy/label_commands.py` writes per-demo labels: the grasp point (the
  object or handle the gripper first touches) and the place point (where the object ends), in the world frame,
  plus `kv_text`. `CommandDataset.__getitem__` (`policy/variants.py`) moves the points into the robot base frame
  of the current frame (`world_to_base`) and adds 2 cm Gaussian noise (`point_noise_cm`).
- **Evaluation, perfect command.** `policy/commands_gt.py: perfect_command(env, task)` reads the same two points
  from the simulator at reset, and the same `kv_text`. This is the oracle used in Table 1.
- **Evaluation, perceived command.** `policy/eval_pointer.py: pointer_command` replaces the points with the
  pointing model's (`policy/pointer.py: Pointer.point`) on the camera it trusts most, lifted to 3D with that
  camera's depth. No simulator state is read.

The runner that turns a command into model input is `policy/eval.py: PolicyRunner`. `set_task` builds the
command, `_images` builds the images, and `act` passes images, state, text and any tokens to DEM.

## Per format

**sentence.** Training: `RoboCasaDataset` gives the demo's own instruction (`policy/data.py`). Evaluation:
`PolicyRunner.set_task` calls `self.policy.set_instruction(instruction)` with RoboCasa's `ep_meta["lang"]`.
Images are the raw cameras (`sim.images`).

**kv_text.** Text only. Training: `s["text"] = lb["kv_text"]` in `CommandDataset.__getitem__`. Evaluation:
`perfect_command(...)["kv_text"]`. Examples: `skill open object drawer`, `skill pick place object honey bottle from counter to cabinet`.

**points_2d.** `kv_text` plus dots on the images. Training: `CommandDataset.__getitem__` projects each base-frame
point into each agent-view camera with the fixed camera pose (`base_to_pixel`, `CAM_IN_BASE`) and draws it
(`draw_points`, radius `mark_radius`, default 4 px; green = grasp, red = place). Evaluation:
`PolicyRunner._images` does the same on the live images.

**points_3d_rgb.** `kv_text` plus two tokens. Each point (xyz in the base frame, with a present/absent flag)
goes through Fourier features and a small MLP (`GeoEncoder`) to one token of the language width, plus a learned
slot embedding; `PointDEM._cond` appends the tokens to the 32 language tokens (34 in all). Evaluation:
`commands_gt.points_tensor_input` builds the same `[2, 4]` array each policy call.

**points_3d.** As `points_3d_rgb`, but the images are point maps: `_images` reads the live depth
(`simlib.camera.views`), lifts every pixel to the world, moves it to the base frame, and maps xyz in
[-1.5, 1.5] m to [0, 255] (`pointmap_to_image`). Training reads the re-rendered depth (`policy/rerender.py:
PointMapStore`).

**points_3d_dist** (the "3D point map + 3D target" row). No extra tokens: the command enters through the images.
For each pixel, `distmap_to_image` writes channel 0 = closeness to the grasp point (1 - d / 1.5 m), channel
1 = closeness to the place point (0 if absent), channel 2 = height. The vision encoder sees where the targets are
in its own view, in metres. Training: `CommandDataset.__getitem__` (`DIST_FORMATS`). Evaluation:
`PolicyRunner._images`, with the points from `self.cmd` (perfect or perceived).

**sentence_pm.** The control for `points_3d_dist`: the point-map image with the plain instruction, no target. It
separates the depth input from the 3D target (Table 6: 37% vs 68% for seed 0).

**pose_path.** `kv_text` plus 8 tokens, one per future gripper pose 0.4 s apart (`PATH_LEN`, `PATH_STRIDE`),
from the demo's own future (`CommandDataset.__getitem__`); evaluated only on replayed demo scenes
(`PolicyRunner.demo_path`).

**Primitives.** `CommandDataset` with `primitives_dir`: each frame's text is its demo segment's primitive
(`primitive: reach`, ...; `policy/primitives.py`), the grasp and place slots carry that segment's target and goal,
and the action chunk stops at the segment's end (`RoboCasaDataset.seg_end_fn`). At test time
`policy/prim_eval.py: run_primitive` sets the text and `runner.cmd` for each primitive.

## Checking it yourself

`python scripts/reproduce_row.py 3d --seed 0 --task OpenDrawer` rescores one task of a Table 1 row from its saved
checkpoint (50 episodes, seeds 1000-1049) and compares it with the table's CSV, seed by seed. `--list` shows the
rows and checkpoints. The checkpoint's `config.json` stores its format, so the runner picks the right path above.
