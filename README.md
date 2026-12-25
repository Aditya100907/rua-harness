# rua-harness

**What should an LLM agent tell a robot policy?** This repository studies how a language-model agent should hand
physical work to a small, fast visuomotor policy, measured in the [RoboCasa](https://robocasa.ai) kitchen
simulator. The policy is DEM (a decoupled embodiment model: frozen NeoBERT language tokens, a fine-tuned DINOv3
vision encoder, and an action head that predicts 16 actions and executes 8). We retrain it once per command format
and compare formats, then measure the agent alone against the agent plus the policy on success, time and tokens.

**The policy also needs the name of the task.** It scales the robot state it reads and the actions it returns with the
statistics (1st and 99th percentile) of one of its 18 training tasks. In the single-task evaluation the task is given;
in the agent system the skill the LLM names sets it. Every command format gets the same statistics. GR00T N1.5, our
large-model reference, uses one set of statistics for all tasks and gets only the sentence.

APOLLO Lab, Yale University. Adi Kothari and William Gu, advised by Xiatao Sun.

[![tests](https://github.com/Aditya100907/rua-harness/actions/workflows/tests.yml/badge.svg)](https://github.com/Aditya100907/rua-harness/actions/workflows/tests.yml)

## Main results

All numbers are episodes succeeded over episodes run, on RoboCasa's 18 atomic tasks (50 episodes per task,
seeds 1000-1049), with commands built from simulator ground truth. Full tables: [`docs/paper_tables.md`](docs/paper_tables.md).

| Command format (150k steps) | Training kitchens, 3 training seeds | All-new kitchens |
|---|---|---|
| 3D point map + 3D target | **66%** (61-68%) | **51% / 44%** (seeds 0 / 1) |
| Sentence | 34% (26-48%) | 24% / 10% (300k) |

- The 3D command wins on every training seed, paired episode by episode (258 to 401 episodes gained against 26 to
  74 lost), and its spread across seeds is much smaller than the sentence's.
- The gain comes from the 3D target, not the depth image alone: the same point-map image with a sentence scores 37%.
- In three-step chains across kitchen fixtures, the 3D policy completes 28-33% of chains with
  an oracle base placement, against 2-16% for the sentence policy.

Current work: **primitives**. Each demo is cut into reach, grasp, a constrained move (pull, push, turn, lift,
carry), release and retreat (`policy/primitives.py`), and the policy is commanded with a primitive name plus 3D
geometry, so the agent sequences skills smaller than a RoboCasa task.

## Repository layout

| Path | Contents |
|---|---|
| `policy/` | Data loading, DEM training (`train.py`), evaluation (`eval.py`), command formats (`variants.py`), primitives (`primitives.py`, `prim_eval.py`), pointing model, multi-step chains, Slurm job scripts (`policy/slurm/`) |
| `policy/commander/`, `policy/hexashell_tool/` | The LLM commander and the `run_skill` tool that lets the HexaShell agent call the policy |
| `rua_harness/` | The command schema shared by the agent and the policy (`Command`, skills, text and point encodings) |
| `simlib/` | Simulator helpers shared by both sides: cameras and depth, task setup, ground truth for grading only, parallel episode runner |
| `agent/` | The agent side (HexaShell on RoboCasa) |
| `scripts/` | Summaries, tables and plots built from `results/` |
| `results/` | One CSV per evaluation run (`YYYY-MM-DD_<condition>_<note>.csv`); see [`results/README.md`](results/README.md) |
| `paper/` | Paper source (LaTeX) and generated tables |
| `docs/` | Method notes, protocols and benchmarks; index in [`docs/README.md`](docs/README.md) |
| `setup/` | Environment setup scripts, lock files, HexaShell patches |
| `tests/` | Unit and integration tests |

## Setup

Pinned versions: Python 3.11, RoboCasa v1.0.1 (`425684d`), robosuite `5ce6643`, MuJoCo 3.3.1, numpy 2.2.5.
RoboCasa is installed with `--no-deps` so its pins do not downgrade DEM's dependencies.

```bash
bash setup/setup_dem.sh --assets        # conda env "dem", clones, kitchen assets, a rollout check
python -m robocasa.scripts.download_datasets --split target --source human
```

Exact environments: `setup/lock_mac.txt`, `setup/lock_bouchet.txt`. Full instructions, including the Slurm
cluster setup: [`docs/reproduce.md`](docs/reproduce.md). On a headless Linux machine set `MUJOCO_GL=egl`; on Apple
silicon set `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Usage

```bash
# replay check: a demo's recorded actions must succeed in the simulator
python -m policy.eval --wiring --tasks OpenDrawer --episodes 10

# train (3D point-map command, 3 tasks)
python -m policy.train --format points_3d_dist --tasks PickPlaceCounterToCabinet OpenDrawer TurnOnMicrowave \
  --steps 20000 --batch 64 --cams left wrist --objective mse --out runs/points_3d

# evaluate a checkpoint with perfect commands
python -m policy.eval --ckpt runs/points_3d/ckpt_0020000.pt --tasks OpenDrawer --episodes 50

# primitives: segment demos, then score a primitive checkpoint
python -m policy.primitives trace --tasks OpenDrawer && python -m policy.primitives segment --tasks OpenDrawer
python -m policy.prim_eval --ckpt CKPT --tasks OpenDrawer --mode seq --episodes 50 --out results/prim_seq.csv
```

Evaluation rules: no score counts until the replay test passes and an untrained checkpoint scores about 0%.
Simulator ground truth is used only for grading and for the "perfect command" oracle; the agent never acts on it.

## Tests

```bash
PYTHONPATH=. python -m pytest -q tests
```

CI runs the tests that need no simulator, datasets or GPU; tests that need the full environment skip there.
