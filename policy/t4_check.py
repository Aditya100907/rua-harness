"""T4a gate (orders Dec 18, research file 395): rerun outcomes vs the old rows, and pairs with missing episodes.

Pass: agreement >= 92% over all reran episodes. Prints per run agreement, flips (old -> new), missing episodes per
(run, task) and the array indices to resubmit (line numbers in pairs.txt, 0-based).

    python -m policy.t4_check --t4 $SCR/t4a
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t4", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t4 = Path(a.t4)
    sel = json.load(open(t4 / "selection.json"))
    pairs = [ln.split() for ln in open(t4 / "pairs.txt") if ln.strip()]
    tot = agree = 0
    flips = {"0->1": 0, "1->0": 0}
    report, redo = {}, []
    for idx, (note, task) in enumerate(pairs):
        want = set(sel["runs"][note]["tasks"][task])
        got = {}
        for f in glob.glob(str(t4 / note / f"{task}_shard*.csv")):
            for r in csv.DictReader(open(f)):
                if r.get("success") in ("0", "1"):
                    got.setdefault(int(r["seed"]), int(r["success"]))
        miss = sorted(want - set(got))
        if miss:
            redo.append(idx)
        rep = report.setdefault(note, {"n": 0, "agree": 0, "missing": 0})
        rep["missing"] += len(miss)
        for s, v in got.items():
            if s not in want:
                continue
            old = sel["runs"][note]["old"][f"{task}:{s}"]
            rep["n"] += 1
            tot += 1
            if old == v:
                rep["agree"] += 1
                agree += 1
            else:
                flips[f"{old}->{v}"] += 1
    for note, r in report.items():
        print(f"{note}: {r['agree']}/{r['n']} agree ({100 * r['agree'] / max(1, r['n']):.1f}%), missing {r['missing']}")
    pct = 100 * agree / max(1, tot)
    print(f"ALL: {agree}/{tot} agree = {pct:.1f}% (gate >= 92%: {'PASS' if pct >= 92 else 'FAIL'}); flips {flips}")
    print("resubmit indices:", ",".join(map(str, redo)) or "none")
    if a.out:
        json.dump({"runs": report, "agree": agree, "n": tot, "pct": pct, "flips": flips, "redo": redo},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
