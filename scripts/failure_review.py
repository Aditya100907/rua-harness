"""One line per episode from the state log (Dec 20 failure review; rules in docs/video_review_rules.md).

Reads <dir>/<Task>_ep<NNN>_state.npz (policy/eval.py --state-log) and prints, per episode: steps; closest gripper
distance to the commanded point (gpos vs tpos) and to the target body (dist; in --referent-clean runs that is the
ORIGINAL object, the commanded point is on the pointed one); each close (gripper command crossing from <= 0 to > 0):
step, gripper position, distance to point and to target, contact (any finger / both fingers) within 20 steps;
object height over time (max and step, end); task fixture joint move; gripper at the end. Then a label from the
set fixed before labelling (experiment log, Dec 20):
  no_approach, wrong_object, approach_no_close, close_miss, grasp_no_lift, lift_lost, held_not_placed,
  touch_no_actuate, other.

    python scripts/failure_review.py --dir runs/eval_media/fr20_t3b --task PickPlaceCounterToCabinet --seeds 1000 1001
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

NEAR, WIN, LIFT = 0.05, 20, 0.03


def closes(grip: np.ndarray) -> list[int]:
    g = np.asarray(grip) > 0
    return [int(i) for i in range(len(g)) if g[i] and (i == 0 or not g[i - 1])]


def _cm(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def review(a: dict, pointed_is_other: bool) -> dict:
    gpos, tpos = a["gpos"], a["tpos"]
    dptr = np.linalg.norm(gpos - tpos, axis=1) if np.isfinite(tpos).any() else np.full(len(gpos), np.nan)
    dtgt = a["dist"]
    touch, two = a["touch"] > 0, a["two"] > 0
    dz = a["obj_dz"] if "obj_dz" in a else np.full(len(gpos), np.nan)
    fixture = not np.isfinite(dz).any()
    cl = []
    for s in closes(a["grip"]):
        w = slice(s, min(s + WIN, len(gpos)))
        lf = bool(a["touch_l"][w].any()) if "touch_l" in a else None
        rf = bool(a["touch_r"][w].any()) if "touch_r" in a else None
        cl.append(dict(step=s, g=gpos[s], dptr=dptr[s], dtgt=dtgt[s], touch=bool(touch[w].any()), two=bool(two[w].any()),
                       lf=lf, rf=rf))
    out = dict(n=len(gpos), dptr_min=np.nanmin(dptr) if np.isfinite(dptr).any() else math.nan,
               dptr_at=int(np.nanargmin(dptr)) if np.isfinite(dptr).any() else -1,
               dtgt_min=float(dtgt.min()), dtgt_at=int(dtgt.argmin()), closes=cl,
               dz_max=float(np.nanmax(dz)) if not fixture else math.nan,
               dz_at=int(np.nanargmax(dz)) if not fixture else -1, dz_end=float(dz[-1]) if not fixture else math.nan,
               jmove=float(np.max(a["jmove"])) if "jmove" in a and len(a["jmove"]) else math.nan,
               g_end=gpos[-1], dptr_end=dptr[-1], dtgt_end=dtgt[-1], touch_end=bool(touch[-1]), fixture=fixture)
    out["label"] = label(out, pointed_is_other)
    return out


def label(o: dict, pointed_is_other: bool) -> str:
    """Rules fixed before labelling. 'near' = within 5 cm. The commanded object is the pointed one (dptr) when
    pointed_is_other (T3b referent test), else the target body (dtgt)."""
    dcmd = o["dptr_min"] if pointed_is_other else o["dtgt_min"]
    near_cl = [c for c in o["closes"] if (c["dptr"] if pointed_is_other else c["dtgt"]) <= NEAR]
    if dcmd > NEAR:
        return "wrong_object" if pointed_is_other and o["dtgt_min"] <= NEAR else "no_approach"
    if o["fixture"]:
        return "touch_no_actuate" if any(c["touch"] for c in o["closes"]) or o["dtgt_min"] <= 0.005 else (
            "approach_no_close" if not near_cl else "close_miss")
    if not near_cl:
        return "approach_no_close"
    if not any(c["touch"] for c in near_cl):
        return "close_miss"
    if not (o["dz_max"] >= LIFT):
        return "grasp_no_lift"
    if o["dz_end"] < 0.01 and not o["touch_end"]:
        return "lift_lost"
    return "held_not_placed"


def line(seed: int, o: dict) -> str:
    cl = "; ".join(f"s{c['step']} at ({c['g'][0]:.2f},{c['g'][1]:.2f},{c['g'][2]:.2f}) ptr {_cm(c['dptr'])} tgt "
                   f"{_cm(c['dtgt'])} cm touch {'Y' if c['touch'] else 'n'} two {'Y' if c['two'] else 'n'}"
                   + ("" if c["lf"] is None else f" L {'Y' if c['lf'] else 'n'} R {'Y' if c['rf'] else 'n'}")
                   for c in o["closes"][:6]) or "none"
    more = f" (+{len(o['closes']) - 6} more)" if len(o["closes"]) > 6 else ""
    h = ("fixture joint move max %.3f" % o["jmove"]) if o["fixture"] else (
        f"object height max {_cm(o['dz_max'])} cm at s{o['dz_at']}, end {_cm(o['dz_end'])} cm")
    return (f"seed {seed}: {o['n']} steps; closest to point {_cm(o['dptr_min'])} cm (s{o['dptr_at']}), to target "
            f"{_cm(o['dtgt_min'])} cm (s{o['dtgt_at']}); closes {len(o['closes'])}: {cl}{more}; {h}; end gripper "
            f"({o['g_end'][0]:.2f},{o['g_end'][1]:.2f},{o['g_end'][2]:.2f}) ptr {_cm(o['dptr_end'])} tgt "
            f"{_cm(o['dtgt_end'])} cm, touching {'Y' if o['touch_end'] else 'n'} -> {o['label']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--pointed-is-other", action="store_true", help="T3b referent test: the point is on another object")
    a = ap.parse_args()
    for s in a.seeds:
        f = Path(a.dir) / f"{a.task}_ep{s - a.seed0:03d}_state.npz"
        if not f.exists():
            print(f"seed {s}: no state log {f}")
            continue
        d = dict(np.load(f, allow_pickle=True))
        print(line(s, review(d, a.pointed_is_other)), flush=True)


if __name__ == "__main__":
    main()
