# Pointing model

A small learned pointer that gives the grasp point (and, for pick tasks, the place point) from images and
words, as a replacement for the agent's own pointing. Written Sun Nov 29 2026.

Why: Qwen3-VL-8B as the commander points 10 to 16 cm from the target (journal, Nov 28 14:42), and the
points_2d policy's tolerance is flat only to about 10 cm. Adi allowed training a pointer on simulator
ground truth, training kitchens and objects only, with images only at test (docs/STANDING_ORDERS.md, answer 2).

## What it is

| piece | choice |
|---|---|
| input | one 256 x 256 camera image (left, right or wrist) and a text, "grasp: <words>" or "place: <words>" |
| output | a 64 x 64 heatmap (4 px cells), decoded to a pixel (argmax plus a 5 x 5 soft-argmax), and a probability that the point is visible in this camera |
| image backbone | DINOv3 ConvNeXt-B (`facebook/dinov3-convnext-base-pretrain-lvd1689m`, the encoder DEM uses), frozen; stages at strides 8, 16, 32 |
| text backbone | NeoBERT (DEM's language encoder), frozen, 32 tokens |
| trained head | 1x1 projections of the 3 stages to 128 channels summed at stride 8, FiLM from the mean text token plus a camera embedding, one cross-attention layer (pixels to text tokens), 2 conv blocks, upsample to 64 x 64 |
| loss | cross-entropy against a Gaussian (sigma 1 cell) at the true pixel, on samples where the point is visible; plus 0.5 x binary cross-entropy on visibility |
| at test | the model runs on every camera; the camera with the highest visibility x peak probability wins; its pixel is lifted to 3D with that camera's depth |

Code: `policy/pointer.py` (model, `train`, `eval`), `policy/pointer_data.py` (samples),
`policy/eval_pointer.py` (policy episodes, command_mode `pointer`), `Episode(pointer=...)` in
`policy/commander/server.py` and `--pointer` in `policy/commander/open_model.py` (agent's words, model's
points). Jobs: `policy/slurm/pointer_data.sbatch`, `pointer_train.sbatch`, `pointer_eval_array.sbatch`.
Tests: `tests/test_pointer.py`.

## Labels and data (split v2)

The label is what `commands_gt.perfect_command` gives at that frame: pick tasks, the target object's body
position (grasp) and the destination (place); fixture tasks, the task's part (handle, button, knob, lever)
nearest the gripper. Left and right projections use `variants.base_to_pixel` (the policy's drawing
convention; it agrees with the live camera pose to 0.02 to 0.03 px); the wrist uses the live camera pose.
Visible = inside the image and the depth at the pixel no more than 10 cm in front of the point.

| set | demos | frames | use |
|---|---|---|---|
| train | `objsplit2_train_all18` (no held-out object or near-twin anywhere in the scene), 17 tasks (not NavigateKitchen), minus the last 50 demos of each smoke task | 0, 15%, 30% of the demo | training |
| heldout_seen | last 50 demos of each smoke task that pass the v2 object filter (27 pick-place, 42 drawer, 44 microwave) | 0 | seen objects, unseen scenes |
| val_unseen | `objsplit2_val`: pick-place to cabinet 35, to stove 30, sink to counter 22; the target category is held out | 0 | unseen objects |

The locked v2 test half (`objsplit2_test.json`) is not used.

## Results

(filled in below as runs finish)
