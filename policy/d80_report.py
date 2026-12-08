"""D80 hand-off report (Adi, Dec 8): which half of a primitive chain loses the object.

Per episode, from the per-step log prim_eval --handoff writes (phase, object z, gripper-target contact, gripper
command; grading only): lifted = the object 3 cm above its first logged height while touched. Outcome:
  never_lifted (and in which phase the episode ended), lost_closed (contact lost while the gripper is commanded closed:
  a slip or drop, with the phase it happened in), released (contact lost after an open command), held_to_end.
References on the same tasks and init states: arm P alone (bridging check b0 row) and arm A alone (gate 2 mse 10k row).

  python -m policy.d80_report --dir $SCR/d80
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np

from policy import paths

TASKS = ["alphabet_soup", "butter", "milk", "orange_juice", "tomato_sauce"]
INITS = range(4)


def outcome(npz) -> tuple[str, str]:
    z, touch, grip, ph = npz["obj_z"], npz["touch"], npz["grip"], npz["phase"]
    if not len(z):
        return "no_steps", ""
    lifted = np.flatnonzero((z - z[0] >= 0.03) & (touch > 0))
    if not len(lifted):
        return "never_lifted", str(ph[-1])
    L = int(lifted[0])
    lost = np.flatnonzero(touch[L:] == 0)
    if not len(lost):
        return "held_to_end", str(ph[-1])
    k = L + int(lost[0])
    return ("lost_closed" if grip[k] > 0 else "released"), str(ph[k])


def ref_rows(note: str, prefix: str) -> dict:
    out = {}
    for t in TASKS:
        for f in glob.glob(str(paths.REPO / "results" / "parts" /
                               f"libero_pilot_{note}_LIVING_ROOM_SCENE2_pick_up_the_{t}_and_put_it_in_the_basket"
                               / f"{prefix}_shard*.csv")):
            for r in csv.DictReader(open(f)):
                if int(r["episode"]) in INITS:
                    out.setdefault((t, int(r["episode"])), int(r["success"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    res = {}
    for h in ("ap", "pa"):
        rows, outs = {}, Counter()
        per = []
        for t in TASKS:
            for r in csv.DictReader(open(d / f"{h}_{t}.csv")):
                i = int(r["episode"])
                rows[(t, i)] = int(r["success"])
                f = d / f"{h}_{t}" / f"LIVING_ROOM_SCENE2_pick_up_the_{t}_and_put_it_in_the_basket_ep{i:03d}_handoff.npz"
                o, ph = outcome(np.load(f)) if f.exists() else ("no_log", "")
                if not int(r["success"]):
                    outs[f"{o}@{ph}"] += 1
                per.append(dict(task=t, init=i, success=int(r["success"]), outcome=o, phase=ph,
                                ran=r["prim_seq"], failed_at=r["failed_at"], lifted_a=r.get("lifted_a", "")))
        res[h] = {"success": f"{sum(rows.values())}/{len(rows)}", "failures": dict(outs), "episodes": per}
    pa, aa = ref_rows("bridgecheck_b0", "P"), ref_rows("gate2_mse10k", "A")
    res["P_alone_b0"] = f"{sum(pa.values())}/{len(pa)}"
    res["A_alone_gate2"] = f"{sum(aa.values())}/{len(aa)}"
    per_task = {}
    for t in TASKS:
        per_task[t] = {k: sum(v.get((t, i), 0) for i in INITS) for k, v in
                       (("A", aa), ("P", pa), ("ap", {(e["task"], e["init"]): e["success"] for e in res["ap"]["episodes"]}),
                        ("pa", {(e["task"], e["init"]): e["success"] for e in res["pa"]["episodes"]}))}
    res["per_task_successes_of_4"] = per_task
    print(json.dumps({k: (v if k not in ("ap", "pa") else {kk: vv for kk, vv in v.items() if kk != "episodes"})
                      for k, v in res.items()}, indent=1))
    (d / "d80_report.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
