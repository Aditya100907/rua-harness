"""Paper tables with explicit selection rules (scripts/make_tables.py pools every CSV, which mixes steps,
sweep modes and old runs). Writes paper/tables/{format_study,all18,sweeps}.tex and results/paper_tables.md.

Selection:
  format study  results/*policy_only_fs_mse_<format>[_seedN]_20000_<Task>.csv (final checkpoint, perfect
                commands, no sweep mode); seeds pooled per format; Wilson 95% interval on the pooled count.
  18 tasks      results/*policy_only_fs_mse_sentence_all18_<step>_<Task>.csv, mean over tasks per step.
  sweeps        results/*policy_only_fs_mse_<run>_20000_<mode>_<Task>.csv, pooled over seeds per format and mode.
  held-out      results/*policy_only_<run>_<step>[_heldoutval[_<tag>]]_<Task>.csv for object-split runs
                (f5_*_objsplit*, gen_*). Runs on split v1 are labelled "rough (leaky split v1)"
                (docs/heldout_split.md); only split v2 (objsplit2_*, gen_v2_*) counts for the paper.
  baselines     results/*policy_only_dp_smoke[_seedN]_20000_<Task>.csv (Diffusion Policy) and
                results/*policy_only_fsc_<run>[_seedN]_20000_<Task>.csv (test-time labels) as extra format-study rows.
  18 tasks, all runs  results/*policy_only_<fs_mse_<format>_all18|dp_all18>_<step>_<Task>.csv.
  twin scenes   results/*policy_only_tw_<run>_<step>_<twinL3|twinpoint>_PickPlaceCounterToCabinetTwin.csv, with went_to.
  run sweeps    results/*policy_only_<tw_*|gen_v2_*|*namedrop|fsc_*>_20000_<mode>_<Task>.csv, seeds pooled (markdown only).
    python scripts/make_paper_tables.py
"""
from __future__ import annotations

import collections
import csv
import glob
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["OpenDrawer", "PickPlaceCounterToCabinet", "TurnOnMicrowave"]
SHORT = {"OpenDrawer": "Drawer", "PickPlaceCounterToCabinet": "Pick-place", "TurnOnMicrowave": "Microwave"}
FORMATS = ["sentence", "kv_text", "points_2d", "points_3d_rgb", "points_3d", "pose_path"]
MODES = ["err0cm", "err1cm", "err2cm", "err5cm", "err10cm", "err20cm", "err40cm", "distractor", "distractor10pct", "distractor30pct", "drop_point", "drop_name",
         "drop_source", "rename_thing", "no_command", "blank_images", "name_swap", "distractor_noname"]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def count(f):
    r = list(csv.DictReader(open(f)))
    return sum(int(x["success"]) for x in r), len(r)


def cell(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f} [{100 * lo:.0f}, {100 * hi:.0f}] (n={n})" if n else "-"


# commander rows: results/*_agent_plus_policy_<commander>_<run>_<step>_<Task>.csv
COMMANDERS = {"rules": "Rules + SAM 3 (no LLM)", "vlm_qwen3vl8b": "Qwen3-VL-8B", "vlm_qwen3vl8b_snap": "Qwen3-VL-8B + snap",
              "vlm_qwen3vl8b_snapall": "Qwen3-VL-8B + snap (all fixture parts)"}
CM_CKPTS = ["fs_mse_sentence", "fs_mse_kv_text", "fs_mse_points_2d", "fsc_points_2d"]


def _median(xs):
    xs = sorted(xs)
    return (xs[len(xs) // 2] + xs[(len(xs) - 1) // 2]) / 2 if xs else None


def commanders(res):
    pat = re.compile(r"agent_plus_policy_(rules|vlm_qwen3vl8b_snapall|vlm_qwen3vl8b_snap|vlm_qwen3vl8b)_(\w+?)_(\d+)_(" + "|".join(TASKS) + r")\.csv$")
    cells = collections.defaultdict(lambda: {"rows": []})
    for f in sorted(glob.glob(str(res / "*agent_plus_policy_*.csv"))):
        m = pat.search(Path(f).name)
        if not m or m.group(2) not in CM_CKPTS:
            continue
        com, run, step, task = m.groups()
        if com == "vlm_qwen3vl8b_snap" and task == "TurnOnMicrowave":
            continue      # one snap candidate on fixtures before Nov 28 15:20 (= perfect point); snapall replaces it
        cells[(com, run, int(step), task)]["rows"] += list(csv.DictReader(open(f)))
    md = ["", "## Who writes the command (one skill per episode for rules; same seeds as the perfect row)", "",
          "Success % [Wilson 95% CI] (episodes); median grasp-point error in cm vs the perfect point (grading only).", "",
          "| Checkpoint | Step | Commander | " + " | ".join(SHORT[t] for t in TASKS) + " |", "|---|---|---|---|---|---|"]
    tex_rows = []
    for run in CM_CKPTS:
        steps = sorted({k[2] for k in cells if k[1] == run})
        for st in steps:
            for com in COMMANDERS:
                if not any((com, run, st, t) in cells for t in TASKS):
                    continue
                seeds, row_c, row_t = {}, [], []
                for t in TASKS:
                    rows = cells.get((com, run, st, t), {"rows": []})["rows"]
                    seeds[t] = {int(r["seed"]) for r in rows}
                    k, n = sum(int(r["success"]) for r in rows), len(rows)
                    e = _median([float(r["grasp_err_cm"]) for r in rows if r.get("grasp_err_cm") not in (None, "")])
                    row_c.append(f"{cell(k, n)}" + (f", {e:.1f} cm" if e is not None else "") if n else "-")
                    row_t.append(f"{100 * k / n:.0f}" if n else "-")
                # perfect commands, same checkpoint and the same seeds
                pc, pt = [], []
                for t in TASKS:
                    k = n = 0
                    for f in glob.glob(str(res / f"*policy_only_{run}_{st}_{t}.csv")):
                        for r in csv.DictReader(open(f)):
                            if int(r["seed"]) in seeds[t]:
                                k, n = k + int(r["success"]), n + 1
                    pc.append(cell(k, n) if n else "-")
                    pt.append(f"{100 * k / n:.0f}" if n else "-")
                md.append(f"| {run} | {st} | {COMMANDERS[com]} | " + " | ".join(row_c) + " |")
                md.append(f"| {run} | {st} | perfect (same seeds) | " + " | ".join(pc) + " |")
                r_ = run.replace("_", chr(92) + "_")
                tex_rows.append(f"{r_} & {COMMANDERS[com]} & " + " & ".join(row_t) + r" \\")
                tex_rows.append(f"{r_} & perfect & " + " & ".join(pt) + r" \\")
    tex = ("\\begin{tabular}{llccc}\n\\toprule\nCheckpoint & Commander & Drawer & Pick-place & Microwave \\\\\n"
           "\\midrule\n" + "\n".join(tex_rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return md, tex


def main():
    res = ROOT / "results"
    fmt = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    seeds = collections.defaultdict(set)
    sweep = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    all18 = collections.defaultdict(dict)
    pat_main = re.compile(r"policy_only_fs_mse_(\w+?)(_seed\d)?_20000_(" + "|".join(TASKS) + r")\.csv$")
    pat_sweep = re.compile(r"policy_only_fs_mse_(\w+?)(_seed\d)?_20000_(" + "|".join(MODES) + r")_(" + "|".join(TASKS) + r")\.csv$")
    pat_18 = re.compile(r"policy_only_fs_mse_sentence_all18_(\d+)_(\w+)\.csv$")
    held = collections.defaultdict(lambda: [0, 0])
    pat_ho = re.compile(r"policy_only_((?:f5_\w+?_objsplit2?|gen_\w+?))_(\d+)(?:_heldoutval(?:_(\w+?))?)?_(" + "|".join(TASKS) + r")\.csv$")
    base = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))   # extra format-study rows
    bseeds = collections.defaultdict(set)
    pat_base = re.compile(r"policy_only_(dp_smoke|fsc_\w+?)(_seed\d)?_20000_(" + "|".join(TASKS) + r")\.csv$")
    a18 = collections.defaultdict(lambda: collections.defaultdict(dict))
    pat_a18 = re.compile(r"policy_only_(fs_mse_\w+?_all18|dp_all18)_(\d+)_(\w+)\.csv$")
    twin = {}
    pat_tw = re.compile(r"policy_only_(tw_\w+?)_(\d+)_(twinL3|twinpoint)_PickPlaceCounterToCabinetTwin\.csv$")
    rsweep = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    rseeds = collections.defaultdict(set)
    pat_rs = re.compile(r"policy_only_((?:tw_|gen_v2_|fsc_|fs_mse_\w*namedrop)\w*?)(_seed\d)?_20000_(" + "|".join(MODES) + r")_(" + "|".join(TASKS) + r")\.csv$")
    for f in sorted(glob.glob(str(res / "*.csv"))):
        name = Path(f).name
        m = pat_tw.search(name)
        if m:
            run, step, mode = m.groups()
            rows_ = list(csv.DictReader(open(f)))
            wt = collections.Counter(r.get("went_to", "") for r in rows_)
            twin[(run, int(step), mode)] = (sum(int(r["success"]) for r in rows_), len(rows_), wt)
            continue
        m = pat_a18.search(name)
        if m:
            run, step, task = m.groups()
            a18[run][int(step)][task] = count(f)
            continue
        m = pat_rs.search(name)
        if m:
            run, seed, mode, task = m.groups()
            k, n = count(f)
            rsweep[(run, mode)][task][0] += k
            rsweep[(run, mode)][task][1] += n
            rseeds[(run, mode)].add(seed or "_seed0")
            continue
        m = pat_base.search(name)
        if m:
            run, seed, task = m.groups()
            k, n = count(f)
            base[run][task][0] += k
            base[run][task][1] += n
            bseeds[run].add(seed or "_seed0")
            continue
        m = pat_ho.search(name)
        if m:
            run, step, tag, task = m.groups()
            scene = "held-out val" + (f" {tag}" if tag else "") if "_heldoutval" in name else "seen (seeds)"
            k, n = count(f)
            held[(run, int(step), scene, task)][0] += k
            held[(run, int(step), scene, task)][1] += n
            continue
        m = pat_sweep.search(name)
        if m:
            run, seed, mode, task = m.groups()
            if run in FORMATS:
                k, n = count(f)
                sweep[(run, mode)][task][0] += k
                sweep[(run, mode)][task][1] += n
            continue
        m = pat_main.search(name)
        if m:
            run, seed, task = m.groups()
            if run in FORMATS:
                k, n = count(f)
                fmt[run][task][0] += k
                fmt[run][task][1] += n
                seeds[run].add(seed or "_seed0")
            continue
        m = pat_18.search(name)
        if m:
            step, task = m.groups()
            all18[int(step)][task] = count(f)
    md = ["# Paper tables", "", "Generated by `scripts/make_paper_tables.py`. Success % [Wilson 95% CI] (episodes).", ""]
    tex = {}
    # format study
    md += ["## Format study (3 smoke tasks, regression, 20k steps, perfect commands)", "",
           "| Format | Seeds | " + " | ".join(SHORT[t] for t in TASKS) + " |", "|---|---|---|---|---|"]
    rows = []
    for f_ in FORMATS:
        if f_ not in fmt:
            continue
        c = [cell(*fmt[f_][t]) for t in TASKS]
        md.append(f"| {f_} | {len(seeds[f_])} | " + " | ".join(c) + " |")
        rows.append(f"{f_.replace('_', chr(92) + '_')} & {len(seeds[f_])} & " + " & ".join(
            f"{100 * fmt[f_][t][0] / max(1, fmt[f_][t][1]):.0f}" for t in TASKS) + r" \\")
    for r_ in sorted(base):
        lab = "diffusion_policy (DP baseline)" if r_ == "dp_smoke" else f"{r_[4:]} (test-time labels)"
        c = [cell(*base[r_][t]) if base[r_][t][1] else "-" for t in TASKS]
        md.append(f"| {lab} | {len(bseeds[r_])} | " + " | ".join(c) + " |")
        rows.append(f"{lab.replace('_', chr(92) + '_')} & {len(bseeds[r_])} & " + " & ".join(
            f"{100 * base[r_][t][0] / base[r_][t][1]:.0f}" if base[r_][t][1] else "-" for t in TASKS) + r" \\")
    md += ["", "Rows marked (test-time labels) are the fsc_* runs (grasp points defined as at test time). "
           "fsc runs whose seeds have not reached 20k count fewer seeds. fsc_points_3d_dn_d435 and "
           "fsc_points_3d_dist_dn_d435 score about 0%: unchecked, do not use (docs/research_journal.md, Nov 29)."]
    tex["format_study"] = ("\\begin{tabular}{lcccc}\n\\toprule\nFormat & Seeds & Drawer & Pick-place & Microwave \\\\\n"
                           "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # 18 tasks
    md += ["", "## Stock sentence format on 18 tasks (regression, one seed)", "", "| Step | Tasks | Mean success |", "|---|---|---|"]
    rows = []
    for st in sorted(all18):
        k = sum(v[0] for v in all18[st].values())
        n = sum(v[1] for v in all18[st].values())
        md.append(f"| {st} | {len(all18[st])} | {cell(k, n)} |")
        rows.append(f"{st // 1000}k & {len(all18[st])} & {100 * k / n:.1f} \\\\")
    tex["all18"] = ("\\begin{tabular}{rcc}\n\\toprule\nStep & Tasks & Mean success (\\%) \\\\\n\\midrule\n"
                    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    if all18:
        last = max(all18)
        md += ["", f"Per task at {last}:", "", "| Task | Success |", "|---|---|"]
        for t, (k, n) in sorted(all18[last].items(), key=lambda x: -x[1][0] / x[1][1]):
            md.append(f"| {t} | {cell(k, n)} |")
    # sweeps
    md += ["", "## Part N sweeps (final checkpoints, seeds pooled)", "",
           "| Format | Mode | " + " | ".join(SHORT[t] for t in TASKS) + " |", "|---|---|---|---|---|"]
    rows = []
    for f_ in FORMATS:
        for mode in MODES:
            if (f_, mode) not in sweep:
                continue
            d = sweep[(f_, mode)]
            md.append(f"| {f_} | {mode} | " + " | ".join(cell(*d[t]) if t in d else "-" for t in TASKS) + " |")
            rows.append(f"{f_.replace('_', chr(92) + '_')} & {mode.replace('_', chr(92) + '_')} & " + " & ".join(
                f"{100 * d[t][0] / max(1, d[t][1]):.0f}" if t in d else "-" for t in TASKS) + r" \\")
    tex["sweeps"] = ("\\begin{tabular}{llccc}\n\\toprule\nFormat & Command & Drawer & Pick-place & Microwave \\\\\n"
                     "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # held-out objects (generalization); split v1 rows are rough
    md += ["", "## Held-out objects (object-split runs)", "",
           "Split v1 leaks (held-out objects in other tasks' training scenes and as kitchen decor): rough only.", "",
           "| Run | Step | Scenes | Task | Success | Split |", "|---|---|---|---|---|---|"]
    for (run, st, scene, task), (k, n) in sorted(held.items()):
        lab = "v2" if ("objsplit2" in run or run.startswith("gen_v2_")) else "rough (leaky split v1)"
        md.append(f"| {run} | {st} | {scene} | {task} | {cell(k, n)} | {lab} |")
    # who writes the command: perfect (ground truth), rules + SAM 3 (no LLM), an open VLM
    cm_md, cm_tex = commanders(res)
    md += cm_md
    tex["commanders"] = cm_tex
    # 18 tasks, every run (mean over tasks per step; a step with fewer than 18 tasks is still being scored)
    md += ["", "## 18 tasks, all runs (one seed each, mean over tasks)", "",
           "| Run | Step | Tasks | Mean success |", "|---|---|---|---|"]
    for run in sorted(a18):
        for st in sorted(a18[run]):
            k = sum(v[0] for v in a18[run][st].values())
            n = sum(v[1] for v in a18[run][st].values())
            md.append(f"| {run} | {st} | {len(a18[run][st])} | {cell(k, n)} |")
    # twin scenes (PickPlaceCounterToCabinetTwin, 50 held-out scenes)
    md += ["", "## Twin scenes (L3) and twin-point conflict", "",
           "twinL3: point on the true target. twinpoint: point on the identical twin (name fits both). "
           "went_to: the copy the gripper came within 5 cm of first-closest (target / twin / neither). "
           "'Point followed' = twin / (twin + target) in the twinpoint rows.", "",
           "| Run | Step | Mode | Success | target | twin | neither | Point followed |", "|---|---|---|---|---|---|---|---|"]
    for (run, st, mode) in sorted(twin):
        k, n, wt = twin[(run, st, mode)]
        tg, tw_, ne = wt.get("target", 0), wt.get("twin", 0), wt.get("neither", 0)
        fol = f"{tw_}/{tg + tw_}" if mode == "twinpoint" and tg + tw_ else "-"
        md.append(f"| {run} | {st} | {mode} | {cell(k, n)} | {tg} | {tw_} | {ne} | {fol} |")
    # sweeps of the newer run families (final checkpoint, seeds pooled)
    md += ["", "## Sweeps of twin, split-v2, name-dropout and test-time-label runs (20k, seeds pooled)", "",
           "| Run | Seeds | Mode | " + " | ".join(SHORT[t] for t in TASKS) + " |", "|---|---|---|---|---|---|"]
    for (run, mode) in sorted(rsweep, key=lambda x: (x[0], MODES.index(x[1]))):
        d = rsweep[(run, mode)]
        md.append(f"| {run} | {len(rseeds[(run, mode)])} | {mode} | " + " | ".join(cell(*d[t]) if t in d else "-" for t in TASKS) + " |")
    (ROOT / "results" / "paper_tables.md").write_text("\n".join(md) + "\n")
    for k, v in tex.items():
        (ROOT / "paper" / "tables" / f"{k}.tex").write_text(v)
    print("\n".join(md[:20]))


if __name__ == "__main__":
    main()
