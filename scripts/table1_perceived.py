"""Table 1: oracle vs perceived commands, per task, 18 tasks x 50 episodes (seeds 1000-1049), final (150k) checkpoints.

Oracle = 3D points from the simulator labels; perceived = pointing model (pointer_v1) + depth (policy/eval_pointer.py).
The sentence policy has no target to perceive, so its perceived score equals its oracle score.
Only seeds 1000-1049 are counted, so every cell is paired episode by episode.

    python scripts/table1_perceived.py            # from the repo root, with results/ synced from the cluster
"""
import csv
import glob
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TASKS = ["CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug", "NavigateKitchen", "OpenCabinet",
         "OpenDrawer", "OpenStandMixerHead", "PickPlaceCounterToCabinet", "PickPlaceCounterToStove",
         "PickPlaceDrawerToCounter", "PickPlaceSinkToCounter", "PickPlaceToasterToCounter", "SlideDishwasherRack",
         "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave", "TurnOnSinkFaucet"]
SEEDS = set(range(1000, 1050))

# (row, seed, scene) -> results/parts/<prefix><Task>/ folder prefix, or a results/*.csv glob prefix
CELLS = {
    ("3d oracle", 0, "target"): ("csv", "*_policy_only_fsc_points_3d_dist_all18_150000_"),
    ("3d oracle", 1, "target"): ("csv", "*_policy_only_fsc_points_3d_dist_all18_seed1_150000_"),
    ("3d oracle", 2, "target"): ("csv", "*_policy_only_fsc_points_3d_dist_all18_seed2_150000_"),
    ("3d oracle", 0, "all_new"): ("parts", "d36_all_new_3d_all18_150k_"),
    ("3d oracle", 1, "all_new"): ("parts", "d41_all_new_3d_all18_seed1_150k_"),
    ("3d oracle", 2, "all_new"): ("parts", "T1_oracle_3d_s2_150k_all_new_"),
    ("sentence", 0, "target"): ("csv", "*_policy_only_fs_mse_sentence_all18_150000_"),
    ("sentence", 1, "target"): ("csv", "*_policy_only_fs_mse_sentence_all18_seed1_150000_"),
    ("sentence", 2, "target"): ("csv", "*_policy_only_fs_mse_sentence_all18_seed2_150000_"),
}
for s in (0, 1, 2):
    for sc in ("target", "all_new"):
        CELLS[("3d perceived", s, sc)] = ("parts", f"T1_perceived_3d_s{s}_150k_{sc}_")
    CELLS[("sentence", s, "all_new")] = ("parts", f"T1_sentence_s{s}_150k_all_new_")


def outcomes(kind: str, prefix: str, task: str) -> dict:
    """seed -> success for one (cell, task); exact task-name match (other folders share the prefix)."""
    if kind == "csv":
        files = sorted(glob.glob(str(REPO / "results" / f"{prefix}{task}.csv")))
    else:
        files = sorted(glob.glob(str(REPO / "results" / "parts" / f"{prefix}{task}" / "*.csv")))
    out = {}
    for f in files:
        for r in csv.DictReader(open(f)):
            if r.get("task", task) == task and int(r["seed"]) in SEEDS:
                out[int(r["seed"])] = int(r["success"])
    return out


def main() -> None:
    data = {k: {t: outcomes(*v, t) for t in TASKS} for k, v in CELLS.items()}
    for sc in ("target", "all_new"):
        print(f"\n## {sc} kitchens: successes of 50 per task (seed 0 / 1 / 2); '-' = not yet run\n")
        print("| task | 3D oracle | 3D perceived | sentence |\n|---|---|---|---|")
        tot = {}
        for t in TASKS:
            cells = []
            for row in ("3d oracle", "3d perceived", "sentence"):
                vals = []
                for s in (0, 1, 2):
                    d = data[(row, s, sc)][t]
                    vals.append(f"{sum(d.values())}" + ("" if len(d) == 50 else f"({len(d)})") if d else "-")
                    a = tot.setdefault((row, s), [0, 0])
                    a[0] += sum(d.values()); a[1] += len(d)
                cells.append(" / ".join(vals))
            print(f"| {t} | " + " | ".join(cells) + " |")
        print("| **total** | " + " | ".join(
            " / ".join(f"{tot[(row, s)][0]}/{tot[(row, s)][1]}" for s in (0, 1, 2))
            for row in ("3d oracle", "3d perceived", "sentence")) + " |")
        # paired: perceived vs oracle, per seed
        for s in (0, 1, 2):
            g = l = 0
            for t in TASKS:
                o, p = data[("3d oracle", s, sc)][t], data[("3d perceived", s, sc)][t]
                for seed in set(o) & set(p):
                    g += int(p[seed] and not o[seed]); l += int(o[seed] and not p[seed])
            if g or l:
                print(f"- seed {s}: perceived vs oracle, paired episodes: {g} gained, {l} lost")
    print("\nNumbers in parentheses = episodes found when fewer than 50.")


if __name__ == "__main__":
    main()
