"""D85 failure labels per setting (Adi, Dec 8 final label set; aim rule b1 primary, research agent Dec 8).

Reads the state npz files of the D81 reruns and the Dec 4 re-label and labels each failed episode with
policy.state_log.d85_offline under every aim rule. Per setting: counts per primary label (b1), tag counts, the
unlabelled sub-count never_released, chains' grasp_budget_no_close, the number of primary labels that differ from b1
under each other rule, and median target / policy errors (with world z and horizontal parts) for aim misses.

  python -m policy.d85_report --root $SCR/d81 --relabel $SCR/d82_relabel --out $SCR/d85_report.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np

from policy.state_log import RULES, d85_offline


def _arr(z, prefix=""):
    return {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}


def flat_episodes(d: Path, n: int = 50, seed: int = 85):
    """T1d (Dec 18): retry_array.sbatch layout, offset 0 with --state-log: <task>_k0_shard*.csv rows and
    media_k0/<task>_ep<i>_state.npz. Episodes that failed again; n of them, round robin over tasks (seeded)."""
    fails = {}
    for f in sorted(glob.glob(str(d / "*_k0_shard*.csv"))):
        for r in csv.DictReader(open(f)):
            if r.get("success") != "0":
                continue
            st = d / "media_k0" / f"{r['task']}_ep{int(r['episode']):03d}_state.npz"
            if st.exists():
                fails.setdefault(r["task"], []).append((r, st))
    rng = np.random.default_rng(seed)
    order = {t: [v[i] for i in rng.permutation(len(v))] for t, v in sorted(fails.items())}
    picked = []
    while len(picked) < n and any(order.values()):
        for t in sorted(order):
            if order[t] and len(picked) < n:
                picked.append(order[t].pop(0))
    for r, st in picked:
        yield d.name, f"{r['task']}_s{r['seed']}", _arr(np.load(st)), r, False, {}


def episodes(root: Path, relabel: Path | None):
    """yield (setting, episode id, arrays, csv row, bad_handover, extra)"""
    files = sorted(glob.glob(str(root / "robocasa_single" / "*.csv")))
    ref = next((h for h in (next(csv.reader(open(f)), []) for f in files) if "success" in h), None)
    for f in files:
        # one episode per file; preempted passes append rows: the last row matches the last saved state npz. A pass
        # that appended after a truncation left 9 files without a header: they take the header of the others when the
        # column count matches
        raw = list(csv.reader(open(f)))
        if raw and "success" not in raw[0]:
            if ref is None or len(raw[-1]) != len(ref):
                continue
            raw = [ref] + raw
        for r in [dict(zip(raw[0], x)) for x in raw[1:]][-1:]:
            st = glob.glob(str(Path(f).with_suffix("")) + "/**/*_state.npz", recursive=True)
            if st and not int(r["success"]):
                yield "robocasa_single", f"{r['task']}_s{r['seed']}", _arr(np.load(st[0])), r, False, {}
    for f in sorted(glob.glob(str(root / "robocasa_chain" / "*_shard*.csv"))):
        for r in csv.DictReader(open(f)):
            if int(r["success"]) or not r.get("d82_step"):
                continue
            ch = Path(f).name.split("_")[0]
            st = root / "robocasa_chain" / "video" / "state" / f"{ch}_seed{r['seed']}_state.npz"
            if not st.exists():
                continue
            k = int(r["d82_step"])
            ho = r.get("d82_handover", "")
            yield ("robocasa_chain", f"{ch}_s{r['seed']}", _arr(np.load(st), f"s{k}_"), r,
                   ho.startswith(("prev_check", "tilt")),
                   {"grasp_budget_no_close": r.get("d82_grasp_budget_no_close", "")})
    for f in sorted(glob.glob(str(root / "libero_p" / "*.csv"))):
        name = Path(f).stem
        for r in csv.DictReader(open(f)):
            if int(r["success"]):
                continue
            st = glob.glob(str(root / "libero_p" / "**" / f"{name}_ep{int(r['episode']):03d}_state.npz"), recursive=True)
            if st:
                yield "libero_p", f"{name}_i{r['episode']}", _arr(np.load(st[0])), r, False, {}
    if relabel is not None:
        for f in sorted(glob.glob(str(relabel / "s*" / "*.csv"))):
            for r in csv.DictReader(open(f)):
                st = glob.glob(str(Path(f).parent / "*" / f"{r['task']}_seed{r['seed']}" / "*_state.npz"))
                if st and not int(r["success"]):
                    yield "dec4_sentence", f"{Path(f).parent.name}_{r['task']}_s{r['seed']}", _arr(np.load(st[0])), \
                        r, False, {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--relabel", default="")
    ap.add_argument("--flat", nargs="*", default=[], help="retry_array offset-0 --state-log folders (T1d), 50 each")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    import itertools
    src = itertools.chain(episodes(Path(a.root), Path(a.relabel) if a.relabel else None),
                          *(flat_episodes(Path(d)) for d in a.flat))
    for setting, eid, arr, r, bad, extra in src:
        has_obj = bool(np.isfinite(arr["obj_dz"]).any())
        lab = {rule: d85_offline(arr, rule, 20.0, has_obj, bad) for rule in RULES}
        rows.append({"setting": setting, "episode": eid, **{f"label_{k}": v["label"] for k, v in lab.items()},
                     **{k: v for k, v in lab["b1"].items() if k != "label"}, **extra})
    rep = {}
    for s in sorted({x["setting"] for x in rows}):
        R = [x for x in rows if x["setting"] == s]
        aim = [x for x in R if x["label_b1"] == "aim_miss"]
        med = lambda k: (round(float(np.median([float(x[k]) for x in aim if x[k] != ""])), 1)    # noqa: E731
                         if any(x[k] != "" for x in aim) else "")
        rep[s] = {"n_failed": len(R),
                  "labels_b1": dict(Counter(x["label_b1"] for x in R)),
                  "tags": dict(Counter(t for x in R for t in x["tags"].split())),
                  "unlabelled_sub": dict(Counter(x["sub"] for x in R if x["label_b1"] == "unlabelled" and x["sub"])),
                  "differ_from_b1": {k: sum(x[f"label_{k}"] != x["label_b1"] for x in R) for k in RULES if k != "b1"},
                  "aim_miss_median_cm": {k: med(k) for k in ("t_o_cm", "g_t_cm", "g_t_z_cm", "g_t_xy_cm", "g_o_cm",
                                                              "g_o_z_cm", "g_o_xy_cm")},
                  "aim_miss_vertical_dominant": sum(1 for x in aim if x["g_o_z_cm"] != "" and
                                                    abs(float(x["g_o_z_cm"])) > float(x["g_o_xy_cm"]))}
        if s == "robocasa_chain":
            rep[s]["grasp_budget_no_close"] = sum(1 for x in R if str(x.get("grasp_budget_no_close", "")) not in ("", "0"))
    json.dump({"per_setting": rep, "episodes": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
