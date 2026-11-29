"""Analysis of eval --log-signals output (explore ideas 1 and 3, Nov 29).

  python -m policy.explore_signals DIR [DIR ...]      (DIR holds signals_<task>_shard<k>.jsonl)

Per task and pooled:
- idea 3, free failure signals: AUROC of (a) mean chunk-overlap disagreement, (b) the last chunk's
  disagreement, (c) hand stall, for telling failed from successful episodes; and a stall hand-back rule
  (the hand moved < 1 cm over W steps) with its false fires on successes and the steps it saves on failures.
- idea 1, progress monitor (if logged): AUROC of the final-state progress for success, and a done rule
  (progress >= thr): fires on successes (and how early), false fires on failures.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

from policy.done_head import auroc


def load(dirs):
    eps = []
    for d in dirs:
        for f in sorted(glob.glob(str(Path(d) / "signals_*.jsonl"))):
            eps += [json.loads(l) for l in open(f) if l.strip()]
    return list({(e["task"], e["seed"]): e for e in eps}.values())


def stall_time(e, window: int, tol: float = 0.01, start: int = 40):
    """First chunk time t >= start where the hand moved < tol over the last `window` steps (chunk starts)."""
    s = e["signals"]
    ts = np.array([r["t"] for r in s])
    p = np.array([r["eef"] for r in s])
    for i in range(len(s)):
        if ts[i] < max(start, window):
            continue
        j = np.searchsorted(ts, ts[i] - window)
        seg = p[j:i + 1]
        if len(seg) >= 2 and np.linalg.norm(seg - seg[-1], axis=1).max() < tol:
            return int(ts[i])
    return None


def done_time(e, thr: float, k: int = 2):
    """First chunk time where progress >= thr on k consecutive chunks."""
    s = [r for r in e["signals"] if "prog" in r]
    run = 0
    for r in s:
        run = run + 1 if r["prog"] >= thr else 0
        if run >= k:
            return int(r["t"])
    return None


def report(eps, label):
    ok = [e for e in eps if e["success"]]
    bad = [e for e in eps if not e["success"]]
    out = {"label": label, "n": len(eps), "success": len(ok)}
    if not ok or not bad:
        return out
    def feat(fn):
        return auroc([fn(e) for e in bad], [fn(e) for e in ok])     # higher = more likely failure
    dis = lambda e: np.mean([r["dis"] for r in e["signals"] if "dis" in r] or [0])
    last = lambda e: ([r["dis"] for r in e["signals"] if "dis" in r] or [0])[-1]
    # compare at matched time: disagreement over the first 160 steps only (both groups still running)
    early = lambda e: np.mean([r["dis"] for r in e["signals"] if "dis" in r and r["t"] < 160] or [0])
    out["auroc_fail_mean_dis"] = round(feat(dis), 3)
    out["auroc_fail_last_dis"] = round(feat(last), 3)
    out["auroc_fail_dis_first160"] = round(feat(early), 3)
    out["mean_dis_success"] = round(float(np.mean([dis(e) for e in ok])), 4)
    out["mean_dis_failure"] = round(float(np.mean([dis(e) for e in bad])), 4)
    for w in (40, 80, 120):
        fo = [stall_time(e, w) for e in ok]
        fb = [stall_time(e, w) for e in bad]
        saved = [e["steps"] - t for e, t in zip(bad, fb) if t is not None]
        out[f"stall{w}_false_on_success"] = f"{sum(t is not None and t < e['steps'] for e, t in zip(ok, fo))}/{len(ok)}"
        out[f"stall{w}_fires_on_failure"] = f"{sum(t is not None for t in fb)}/{len(bad)}"
        out[f"stall{w}_steps_saved_per_failure"] = round(float(np.sum(saved)) / len(bad), 1)
    if all("prog_final" in e for e in eps):
        out["auroc_success_prog_final"] = round(auroc([e["prog_final"] for e in ok], [e["prog_final"] for e in bad]), 3)
        out["prog_final_success_median"] = round(float(np.median([e["prog_final"] for e in ok])), 3)
        out["prog_final_failure_median"] = round(float(np.median([e["prog_final"] for e in bad])), 3)
        out["auroc_success_prog_max"] = round(auroc([max(r["prog"] for r in e["signals"]) for e in ok],
                                                   [max(r["prog"] for r in e["signals"]) for e in bad]), 3)
        for thr in (0.8, 0.9, 0.95):
            to = [done_time(e, thr) for e in ok]
            tb = [done_time(e, thr) for e in bad]
            lead = [e["steps"] - t for e, t in zip(ok, to) if t is not None]
            out[f"done{thr}_fires_on_success"] = f"{sum(t is not None for t in to)}/{len(ok)}"
            out[f"done{thr}_median_steps_before_success"] = int(np.median(lead)) if lead else None
            out[f"done{thr}_false_on_failure"] = f"{sum(t is not None for t in tb)}/{len(bad)}"
    return out


def main() -> None:
    eps = load(sys.argv[1:])
    rows = [report([e for e in eps if e["task"] == t], t) for t in sorted({e["task"] for e in eps})]
    rows.append(report(eps, "pooled"))
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
