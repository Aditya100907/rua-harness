"""ICML item 5: which command format wins per task type (articulated, pick-place, button/knob, navigation).

Reads the policy-only CSVs in results/ (oracle command, 150k checkpoints, seeds 1000-1049, one kitchen set), keeps
the latest row per (run, task, seed), and reports per format and task type: success per policy seed and pooled,
then paired tests of every format pair on matched (policy seed index, task, episode seed) rows: exact two-sided sign
test on discordant pairs, Holm-corrected across all pairs within a task type. Nothing is forced: a format "wins" a
type only if its Holm-adjusted p < 0.05 against every other format with 3 seeds.

    python scripts/format_by_task_type.py --results results --scenes target [--step 150000] [--out table.md]
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
from collections import defaultdict

# policy seed index -> run_id, per format. One entry per trained seed; schedule L = 300k cosine scored at 150k,
# S = 150k cosine (experiment log, Dec 20 recipe check).
FORMATS = {
    "sentence": {0: "fs_mse_sentence_all18", 1: "fs_mse_sentence_all18_seed1", 2: "fs_mse_sentence_all18_seed2"},
    "3D target": {0: "fsc_points_3d_dist_all18", 1: "fsc_points_3d_dist_all18_seed1", 2: "fsc_points_3d_dist_all18_seed2"},
    "point map + sentence": {0: "fsc_sentence_pm_all18", 1: "fsc_sentence_pm_all18_seed1", 2: "fsc_sentence_pm_all18_seed2"},
    "RGB + 3D tokens": {0: "fsc_points_3d_rgb_all18", 1: "fsc_points_3d_rgb_all18_seed1"},
    "2D point": {0: "fs_mse_points_2d_all18"},
}
SCHEDULE = {"fs_mse_sentence_all18": "L", "fs_mse_sentence_all18_seed1": "L", "fs_mse_sentence_all18_seed2": "L",
            "fsc_points_3d_dist_all18": "L", "fsc_points_3d_dist_all18_seed1": "L", "fsc_points_3d_dist_all18_seed2": "S",
            "fsc_sentence_pm_all18": "S", "fsc_sentence_pm_all18_seed1": "S", "fsc_sentence_pm_all18_seed2": "S",
            "fsc_points_3d_rgb_all18": "S", "fsc_points_3d_rgb_all18_seed1": "S", "fs_mse_points_2d_all18": "L"}


def task_type(task: str) -> str:
    """Proposed grouping (to be confirmed by the research agent before the table is used)."""
    if task == "NavigateKitchen":
        return "navigation"
    if task.startswith("PickPlace") or task == "CoffeeSetupMug":
        return "pick-place"
    if task.startswith(("TurnOn", "TurnOff")):
        return "button/knob"
    return "articulated"


def sign_p(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def load(results: str, scenes: str, step: str) -> dict:
    """{run_id: {(task, seed): success}} read ONLY from the plain table files, by name: target =
    *_policy_only_<run>_<step>_<Task>.csv (eval_array's default NOTE); all-new = *_policy_only_icml1_<run>_150k_all_new_
    <Task>.csv. Many other experiments reuse the same run_id (camera swaps, place-error tests, shift tests), so
    columns alone cannot select the table rows. The latest file (date prefix) wins per task."""
    import os
    import re
    rows: dict = defaultdict(dict)
    for fmt in FORMATS.values():
        for run in fmt.values():
            mid = f"{run}_{step}" if scenes == "target" else f"icml1_{run}_150k_all_new"
            pat = re.compile(rf"_policy_only_{re.escape(mid)}_([A-Za-z]+)\.csv$")
            latest = {}
            for f in sorted(glob.glob(f"{results}/*_policy_only_{mid}_*.csv")):
                m = pat.search(os.path.basename(f))
                if m:
                    latest[m.group(1)] = f
            for task, f in latest.items():
                for x in csv.DictReader(open(f)):
                    if 1000 <= int(x["seed"]) <= 1049:          # the table's 50 episode seeds only
                        rows[run][(x["task"], int(x["seed"]))] = int(x["success"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--scenes", default="target")
    ap.add_argument("--step", default="150000")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = load(a.results, a.scenes, a.step)
    lines = [f"# Format by task type ({a.scenes} kitchens, step {a.step}, oracle command)", ""]
    types = ["articulated", "pick-place", "button/knob", "navigation"]
    for fmt, seeds in FORMATS.items():
        got = {s: len(rows.get(r, {})) for s, r in seeds.items()}
        lines.append(f"- {fmt}: rows per policy seed {got}, schedules {[SCHEDULE[r] for r in seeds.values()]}")
    lines += ["", "| format | " + " | ".join(types) + " |", "|---" * (len(types) + 1) + "|"]
    for fmt, seeds in FORMATS.items():
        cells = []
        for ty in types:
            per = []
            for s, r in seeds.items():
                d = {k: v for k, v in rows.get(r, {}).items() if task_type(k[0]) == ty}
                if d:
                    per.append(f"{sum(d.values())}/{len(d)}")
            cells.append(" ; ".join(per) or "-")
        lines.append(f"| {fmt} | " + " | ".join(cells) + " |")
    lines += ["", "Paired tests per type (matched policy seed index, task, episode seed; Holm within type):", ""]
    names = list(FORMATS)
    for ty in types:
        pairs, ps = [], []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a_, b_, n = 0, 0, 0
                for s in set(FORMATS[names[i]]) & set(FORMATS[names[j]]):
                    da, db = rows.get(FORMATS[names[i]][s], {}), rows.get(FORMATS[names[j]][s], {})
                    for k in set(da) & set(db):
                        if task_type(k[0]) != ty:
                            continue
                        n += 1
                        a_ += da[k] > db[k]
                        b_ += db[k] > da[k]
                if n:
                    pairs.append((names[i], names[j], a_, b_, n))
                    ps.append(sign_p(a_, b_))
        adj = holm(ps) if ps else []
        lines.append(f"**{ty}**")
        for (x, y, a_, b_, n), p, q in zip(pairs, ps, adj):
            lines.append(f"- {x} vs {y}: {a_} wins / {b_} losses of {n} pairs, p {p:.3g}, Holm {q:.3g}")
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
