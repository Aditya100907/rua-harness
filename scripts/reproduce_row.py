"""Rescore one Table 1 row from its saved checkpoint, and compare with the number in the table.

    python scripts/reproduce_row.py 3d --seed 0 --task OpenDrawer          # 50 episodes, seeds 1000-1049
    python scripts/reproduce_row.py sentence --seed 1 --task PickPlaceCounterToCabinet --nproc 8
    python scripts/reproduce_row.py --list                                # the rows and their checkpoints

What it does:
  1. Finds the row's checkpoint (CKPT_ROOT/<run>/ckpt_<step>.pt; CKPT_ROOT defaults to the cluster path below,
     override with --ckpt-root or --ckpt).
  2. Runs policy.eval on that task for 50 episodes with seeds 1000-1049 and perfect commands, split over --nproc
     processes (each process takes every nproc-th seed), as the table runs did.
  3. Prints the rescore, the table's count for the same task and seeds (from results/), and how many episodes
     agree seed by seed. Sampling is seeded, so most episodes repeat exactly; a few can differ across machines.

The format (sentence, 3D point map, ...) is read from the checkpoint's own config by policy.eval.PolicyRunner;
docs/how_formats_enter_the_model.md explains how each format reaches the network.
On a machine with no screen set MUJOCO_GL=egl; on a Mac set PYTORCH_ENABLE_MPS_FALLBACK=1.
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CKPT_ROOT = "/nfs/roberts/project/pi_dr877/ak3288/checkpoints"
# Table 1 rows (docs/paper_tables.md): name -> {training seed: (run, step)}
ROWS = {
    "3d": {0: ("fsc_points_3d_dist_all18", 150000), 1: ("fsc_points_3d_dist_all18_seed1", 150000),
           2: ("fsc_points_3d_dist_all18_seed2", 150000)},
    "sentence": {0: ("fs_mse_sentence_all18", 150000), 1: ("fs_mse_sentence_all18_seed1", 150000),
                 2: ("fs_mse_sentence_all18_seed2", 150000)},
    "sentence_300k": {0: ("fs_mse_sentence_all18", 300000), 1: ("fs_mse_sentence_all18_seed1", 300000),
                      2: ("fs_mse_sentence_all18_seed2", 300000)},
}


def table_csv(run: str, step: int, task: str) -> str | None:
    hits = sorted(glob.glob(str(REPO / f"results/*_policy_only_{run}_{step}_{task}.csv")))
    return hits[-1] if hits else None


def by_seed(path: str) -> dict:
    out = {}
    for r in csv.DictReader(open(path)):
        out[int(r["seed"])] = int(r["success"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("row", nargs="?", choices=sorted(ROWS))
    ap.add_argument("--seed", type=int, default=0, help="training seed of the row (0, 1, 2)")
    ap.add_argument("--task", default="OpenDrawer")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--device", default=None, help="cpu, cuda or mps (default: best available)")
    ap.add_argument("--ckpt-root", default=os.environ.get("CKPT_ROOT", CKPT_ROOT))
    ap.add_argument("--ckpt", default="", help="use this checkpoint file instead of the row's")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.row:
        for name, seeds in ROWS.items():
            for s, (run, step) in seeds.items():
                print(f"{name:14s} seed {s}: {a.ckpt_root}/{run}/ckpt_{step:07d}.pt")
        return
    run, step = ROWS[a.row][a.seed]
    ckpt = a.ckpt or f"{a.ckpt_root}/{run}/ckpt_{step:07d}.pt"
    if not Path(ckpt).exists():
        sys.exit(f"checkpoint not found: {ckpt}")
    tmp = Path(tempfile.mkdtemp(prefix="repro_"))
    print(f"rescoring {a.row} seed {a.seed} ({run} at {step}) on {a.task}, {a.episodes} episodes -> {tmp}", flush=True)
    procs = []
    for k in range(a.nproc):
        cmd = [sys.executable, "-m", "policy.eval", "--ckpt", ckpt, "--tasks", a.task, "--episodes", str(a.episodes),
               "--seed0", "1000", "--video", "0", "--shard", str(k), "--nshards", str(a.nproc),
               "--note", f"repro_{run}_{step}", "--out", str(tmp / f"shard{k}.csv")]
        if a.device:
            cmd += ["--device", a.device]
        procs.append(subprocess.Popen(cmd, cwd=REPO, stdout=open(tmp / f"shard{k}.log", "w"),
                                      stderr=subprocess.STDOUT))
    if any(p.wait() for p in procs):
        sys.exit(f"an eval process failed; see {tmp}/shard*.log")
    new = {}
    for f in sorted(tmp.glob("shard*.csv")):
        new.update(by_seed(str(f)))
    k = sum(new.values())
    print(f"rescore: {k}/{len(new)} = {k / max(len(new), 1):.0%}")
    ref = table_csv(run, step, a.task)
    if ref is None:
        print("no table CSV for this row and task in results/ (copy results/ from the cluster to compare)")
        return
    old = {s: v for s, v in by_seed(ref).items() if s in new}
    ko = sum(old.values())
    agree = sum(int(old[s] == new[s]) for s in old)
    print(f"table:   {ko}/{len(old)} = {ko / max(len(old), 1):.0%}  ({Path(ref).name})")
    print(f"same outcome on {agree}/{len(old)} seeds")


if __name__ == "__main__":
    main()
