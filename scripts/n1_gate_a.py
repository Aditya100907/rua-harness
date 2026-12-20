"""N1 gate A readout (research file 405 and its Dec 20 checks). Reads the policy.eval --n1-probe jsonl files.

A0: |predicted - actual| hand end point after the executed steps, world frame; checks whose base moved > 1 cm are
dropped and counted; early (first probed queries) and late (first after the first close) checks apart.
A1: per state, spread = distance of each sample's end point from the samples' mean; per state median and p90.
Reach phase = before the first close and hand > 5 cm from the target (state log dist). Reported pooled over states and
as the median of per-episode medians, with the number of episodes contributing. Bar: reach-phase p90 spread >= 3 cm.
A2 (files with g_cmd and g_true different): share of reach-phase states where at least one sample ends nearer the
pointed object (g_cmd) than the original (g_true)."""
import argparse
import glob
import json
from collections import defaultdict

import numpy as np

BASE_MOVE_M, REACH_M = 0.01, 0.05


def load(pattern: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(pattern)):
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def spread(ends) -> np.ndarray:
    e = np.asarray(ends, float)
    return np.linalg.norm(e - e.mean(0), axis=1)


def reach(r: dict) -> bool:
    return (not r["closed_before"]) and r["dist_target"] is not None and r["dist_target"] > REACH_M


def a0(rows: list[dict]) -> dict:
    out = {}
    for name, sel in (("early", lambda r: not r.get("a0_late")), ("late", lambda r: r.get("a0_late"))):
        ck = [r for r in rows if "a0_pred" in r and sel(r)]
        moved = [r for r in ck if r.get("a0_base_move", 0) > BASE_MOVE_M]
        err = [np.linalg.norm(np.subtract(r["a0_pred"], r["a0_actual"])) for r in ck if r not in moved]
        out[name] = {"n": len(err), "dropped_base": len(moved),
                     "median_cm": float(100 * np.median(err)) if err else None,
                     "p90_cm": float(100 * np.percentile(err, 90)) if err else None}
    return out


def a1(rows: list[dict]) -> dict:
    rs = [r for r in rows if reach(r)]
    p90 = [float(np.percentile(spread(r["ends"]), 90)) for r in rs]
    med = [float(np.median(spread(r["ends"]))) for r in rs]
    by_ep = defaultdict(list)
    for r, v in zip(rs, p90):
        by_ep[(r["task"], r["seed"])].append(v)
    ep = [float(np.median(v)) for v in by_ep.values()]
    # research rule 3: which episodes carry the pooled number (reach-phase state count, median p90 spread in cm)
    per_ep = sorted(([f"{t}:{sd}", len(v), round(100 * float(np.median(v)), 2)] for (t, sd), v in by_ep.items()),
                    key=lambda x: -x[1])
    return {"states": len(rs), "episodes": len(by_ep), "all_states": len(rows), "per_episode": per_ep,
            "p90_pooled_cm": float(100 * np.median(p90)) if p90 else None,
            "p90_ep_median_cm": float(100 * np.median(ep)) if ep else None,
            "median_spread_cm": float(100 * np.median(med)) if med else None,
            "pass_pooled": bool(p90) and bool(100 * np.median(p90) >= 3.0),
            "per_episode_above_3cm": bool(ep) and bool(100 * np.median(ep) >= 3.0)}


def a2(rows: list[dict]) -> dict:
    rs = [r for r in rows if reach(r) and r.get("g_cmd") and r.get("g_true")
          and np.linalg.norm(np.subtract(r["g_cmd"], r["g_true"])) > 1e-3]
    hit = [bool((np.linalg.norm(np.subtract(r["ends"], r["g_cmd"]), axis=1)
                 < np.linalg.norm(np.subtract(r["ends"], r["g_true"]), axis=1)).any()) for r in rs]
    return {"states": len(rs), "any_nearer_pointed": int(sum(hit)),
            "share": float(np.mean(hit)) if hit else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("patterns", nargs="+", help="glob per checkpoint, e.g. 'runs/n1a/n1a_S_*.jsonl'")
    a = ap.parse_args()
    for p in a.patterns:
        rows = load(p)
        print(p, json.dumps({"A0": a0(rows), "A1": a1(rows), "A2": a2(rows)}, indent=1))


if __name__ == "__main__":
    main()
