"""Pointer track, step 1 (Adi Dec 20): where the 3D policy loses with the pointer's targets against oracle targets.

Paired per (task, seed, policy seed) over the Table 1 rows (scripts/table1_perceived.py CELLS), 3 policy seeds, target
and all-new kitchens. Per task: oracle and perceived successes, losses L (oracle ok, perceived fails) and gains G
(the reverse, the run-to-run noise floor), and for the lost episodes the pointer's grasp and place errors: a loss with
an error over ERR_CM is a pointing miss; with both errors at most ERR_CM the point was fine and the episode still failed.
"""
import csv
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table1_perceived import CELLS, REPO, SEEDS, TASKS, outcomes   # noqa: E402

ERR_CM = 5.0


def perceived_rows(prefix: str, task: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(REPO / "results" / "parts" / f"{prefix}{task}" / "*.csv"))):
        for r in csv.DictReader(open(f)):
            if r.get("task", task) == task and int(r["seed"]) in SEEDS:
                out[int(r["seed"])] = r
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main() -> None:
    for sc in ("target", "all_new"):
        print(f"\n## {sc} kitchens, 3 policy seeds pooled (150 paired episodes per task)\n")
        print("| task | oracle | perceived | loss pts | L | G | L with grasp err > 5 | L with place err > 5 | "
              "L with both <= 5 | median grasp err (all) | median place err (all) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        tot = np.zeros(7)
        rows = []
        for t in TASKS:
            O = P = L = G = Lg = Lp = Lok = n = 0
            ge, pe = [], []
            for s in (0, 1, 2):
                o = outcomes(*CELLS[("3d oracle", s, sc)], t)
                pr = perceived_rows(CELLS[("3d perceived", s, sc)][1], t)
                for seed in sorted(set(o) & set(pr)):
                    r = pr[seed]; p = int(r["success"]); n += 1
                    O += o[seed]; P += p
                    g, pl = num(r.get("grasp_err_cm")), num(r.get("place_err_cm"))
                    ge.append(g); pe.append(pl)
                    if o[seed] and not p:
                        L += 1
                        bad_g, bad_p = g > ERR_CM, pl > ERR_CM
                        Lg += bad_g; Lp += bad_p; Lok += (not bad_g and not bad_p)
                    G += (p and not o[seed])
            loss = 100 * (O - P) / n if n else float("nan")
            rows.append((loss, t))
            mg = np.nanmedian(ge) if np.isfinite(ge).any() else float("nan")
            mp = np.nanmedian(pe) if np.isfinite(pe).any() else float("nan")
            print(f"| {t} | {O}/{n} | {P}/{n} | {loss:+.1f} | {L} | {G} | {Lg} | {Lp} | {Lok} | {mg:.1f} | {mp:.1f} |")
            tot += [O, P, L, G, Lg, Lp, Lok]
        N = 150 * len(TASKS)
        print(f"| **total** | {int(tot[0])} | {int(tot[1])} | {100 * (tot[0] - tot[1]) / N:+.1f} | {int(tot[2])} | "
              f"{int(tot[3])} | {int(tot[4])} | {int(tot[5])} | {int(tot[6])} | | |")
        top = sorted(rows, reverse=True)[:6]
        print("\nlargest per-task losses (points):", ", ".join(f"{t} {l:+.1f}" for l, t in top))


if __name__ == "__main__":
    main()
