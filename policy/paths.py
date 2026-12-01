"""Where datasets, frames and runs live on the Mac and on Bouchet.

Override any of them with environment variables:
  RUA_DATA    dataset base (the folder that holds v1.0/), default: RoboCasa's
              DATASET_BASE_PATH, else ~/apollo-lab/robocasa/datasets
  RUA_FRAMES  pre-extracted frames (policy/extract_frames.py)
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

SMOKE_TASKS = ["PickPlaceCounterToCabinet", "OpenDrawer", "TurnOnMicrowave"]
ATOMIC_SEEN = [
    "CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug", "NavigateKitchen",
    "OpenCabinet", "OpenDrawer", "OpenStandMixerHead", "PickPlaceCounterToCabinet",
    "PickPlaceCounterToStove", "PickPlaceDrawerToCounter", "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter", "SlideDishwasherRack", "TurnOffStove", "TurnOnElectricKettle",
    "TurnOnMicrowave", "TurnOnSinkFaucet",
]
# Virtual tasks: same demos (parquet, instructions, env) as the source task, their own frame
# store and labels. PickPlaceCounterToCabinetTwin: every demo re-rendered with a twin of the
# target object on the counter (policy/twin_data.py).
VIRTUAL_TASKS = {"PickPlaceCounterToCabinetTwin": "PickPlaceCounterToCabinet"}
REPO = Path(__file__).resolve().parents[1]
BOUCHET_SCRATCH = Path("/nfs/roberts/scratch/pi_dr877/ak3288")


def data_base() -> Path:
    if os.environ.get("RUA_DATA"):
        return Path(os.environ["RUA_DATA"])
    if BOUCHET_SCRATCH.exists():
        return BOUCHET_SCRATCH / "datasets"
    return Path.home() / "apollo-lab" / "robocasa" / "datasets"


def frames_base() -> Path:
    if os.environ.get("RUA_FRAMES"):
        return Path(os.environ["RUA_FRAMES"])
    if BOUCHET_SCRATCH.exists():
        return BOUCHET_SCRATCH / "frames"
    return Path.home() / "apollo-lab" / "runs" / "frames"


# Self-collected tasks (policy/self_collect.py): "<Task>__self_<tag>" holds the policy's own successful
# rollouts in LeRobot layout under <data_base>/selfimprove/<name>/lerobot, frames under <frames_base>/<name>.
SELF_SEP = "__self_"


def self_task_name(task: str, tag: str) -> str:
    return f"{task}{SELF_SEP}{tag}"


def is_self_task(task: str) -> bool:
    return SELF_SEP in task


def self_task_dir(name: str, base: Path | None = None) -> Path:
    return (Path(base) if base else data_base()) / "selfimprove" / name / "lerobot"


# Pretrain-split human demos (unseen-kitchen fix (b), Nov 29): "<Task>__pre" reads
# <data_base>/v1.0/pretrain/atomic/<Task>/*/lerobot (kitchens 11-60, about 100 demos per task), frames under
# <frames_base>/<Task>__pre, and uses the source task's statistics and instruction set.
PRE_SEP = "__pre"


def is_pre_task(task: str) -> bool:
    return task.endswith(PRE_SEP)


# MimicGen demos (varied-starts helper, Nov 29; docs/varied_starts.md): "<Task>__mg" reads RoboCasa's
# MimicGen dataset for the task (pretrain split, source "mg": <data_base>/v1.0/pretrain/atomic/<Task>/*/mg/demo/*/
# lerobot, 10000 demos, kitchens of the pretrain split), only its first `mg_episodes()` episodes (env
# RUA_MG_EPISODES, default 500; train.py --mg-episodes sets it), frames under <frames_base>/<Task>__mg, and uses
# the source task's statistics and instruction set.
MG_SEP = "__mg"


def is_mg_task(task: str) -> bool:
    return task.endswith(MG_SEP)


def mg_episodes(task: str | None = None) -> int:
    """Demos read per MimicGen task. RUA_MG_EPISODES_TASK ("<Task>__mg=2000,...") overrides it per task
    (research D3, pick-place top-up, Nov 30); frames for an override live under their own RUA_FRAMES."""
    for item in filter(None, os.environ.get("RUA_MG_EPISODES_TASK", "").split(",")):
        name, n = item.split("=")
        if task is not None and name.strip() == task:
            return int(n)
    return int(os.environ.get("RUA_MG_EPISODES", "500"))


def source_task(task: str) -> str:
    """The RoboCasa task behind `task` (itself unless it is a virtual, self-collected, pretrain-split or
    MimicGen task)."""
    if is_self_task(task):
        return task.split(SELF_SEP)[0]
    if is_mg_task(task):
        return task[: -len(MG_SEP)]
    if is_pre_task(task):
        return task[: -len(PRE_SEP)]
    return VIRTUAL_TASKS.get(task, task)


def task_dir(task: str, base: Path | None = None) -> Path:
    """The `lerobot/` folder of a task's target human demos (the source task's, for a virtual task;
    its own folder for a self-collected task)."""
    if is_self_task(task):
        d = self_task_dir(task, base)
        if not d.exists():
            raise FileNotFoundError(f"no self-collected data for {task} at {d}")
        return d
    base = Path(base) if base else data_base()
    if is_mg_task(task):
        hits = sorted((base / "v1.0" / "pretrain" / "atomic" / source_task(task)).glob("*/mg/demo/*/lerobot"))
        if not hits:
            raise FileNotFoundError(f"no MimicGen demos for {task} under {base} (policy/slurm/mg_download.sbatch)")
        return hits[-1]
    if is_pre_task(task):
        hits = sorted((base / "v1.0" / "pretrain" / "atomic" / source_task(task)).glob("*/lerobot"))
        if not hits:
            raise FileNotFoundError(f"no pretrain-split demos for {task} under {base}")
        return hits[-1]
    task = source_task(task)
    hits = sorted((base / "v1.0" / "target" / "atomic" / task).glob("*/lerobot"))
    if not hits:   # composite tasks (frame extraction, subtask-segment training data; policy/data.py)
        hits = sorted((base / "v1.0" / "target" / "composite" / task).glob("*/lerobot"))
    if not hits:
        raise FileNotFoundError(f"no target demos for {task} under {base}")
    return hits[-1]


def horizon(task: str) -> int:
    """Episode step limit RoboCasa uses for a task."""
    from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS
    return int(ATOMIC_TASK_DATASETS[source_task(task)]["horizon"])


def code_commit() -> str:
    # The Bouchet copy is synced by rsync without .git (scripts/sync_bouchet.sh writes COMMIT), but it still
    # holds a stale .git from the first setup (b180b55), so COMMIT must win over git when it exists.
    # Before Nov 28 14:15, cluster results recorded "b180b55-dirty" because of this.
    if os.environ.get("RUA_CODE_COMMIT"):   # a job that rsynced only its own files names its commit here
        return os.environ["RUA_CODE_COMMIT"]
    p = REPO / "COMMIT"
    if p.exists():
        return p.read_text().strip()
    try:
        c = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        if c:
            return c + ("-dirty" if dirty else "")
    except Exception:
        pass
    p = REPO / "COMMIT"            # rsync excludes .git; the sync script writes this file
    return p.read_text().strip() if p.exists() else "unknown"
