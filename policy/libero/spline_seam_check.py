"""Does the B-spline pilot's seam roughness come from our glue? (Adi, Dec 8). Offline, no model, no training.

The rollout (policy/libero/prim_eval.py, seq mode) queries the spline policy every 8 steps; each query decodes the
spline of the remaining segment and runs its first 8 actions. Here the policy is replaced by the ground-truth tokens:
at demo frame t of a primitive segment, fit the remaining demo actions t .. end-1 (spline_glue.fit, as in training),
decode (spline_glue.decode, as at run time), "execute" the first `execute` decoded actions, then t += execute.
So any seam jump left here is the representation plus our glue, with a perfect predictor.

Jump = L2 of the step-to-step change of the executed action over the 6 continuous dims (gripper left out: it is
binarized before execution and its flips would dominate). Reported at chunk starts (boundary) and inside chunks
(ordinary), next to the demo's own step-to-step changes. Also: the error of each executed action against the demo
action at the same frame, at chunk start vs later in the chunk, and the same check with one fit of the whole segment
(no replanning).

  python -m policy.libero.spline_seam_check --prims-dir $SCR/libero_prims --tasks <libero_90/...> --episodes 10
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from policy.libero import spline_glue as SG
from policy.libero.data import load_task_table
from policy.libero.prims import load_labels

CONT = slice(0, 6)


def receding(acts: np.ndarray, execute: int):
    """acts (T, 7) of one segment -> executed (T, 7) and chunk-start flags, refitting every `execute` steps."""
    out, start = [], []
    t = 0
    while t < len(acts):
        dec = SG.decode(SG.fit(acts[t:]))
        run = dec[:min(execute, len(acts) - t)]
        out.append(run)
        start += [1] + [0] * (len(run) - 1)
        t += len(run)
    return np.concatenate(out)[:len(acts)], np.asarray(start[:len(acts)], bool)


def stats(x) -> dict:
    x = np.asarray(x, float)
    return {"n": int(len(x)), "median": round(float(np.median(x)), 4), "p90": round(float(np.percentile(x, 90)), 4)} \
        if len(x) else {"n": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prims-dir", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=10, help="first N labelled demos per task")
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    J = {k: [] for k in ("demo", "rh_boundary", "rh_ordinary", "whole_step")}
    E = {k: [] for k in ("rh_err_start", "rh_err_rest", "whole_err_first8", "whole_err_rest", "rh_err_start_k0")}
    lens = {"pred_vs_true_len_ratio": []}
    for task in a.tasks:
        tb, lab = load_task_table(task), load_labels(a.prims_dir, task)
        for ep in sorted(lab["episodes"])[:a.episodes]:
            s0 = int(tb["starts"][ep])
            for sg in lab["episodes"][ep]["segments"]:
                acts = tb["actions"][s0 + sg["start"]: s0 + sg["end"]].astype(np.float64)
                if len(acts) < 2 * a.execute:
                    continue
                J["demo"] += list(np.linalg.norm(np.diff(acts[:, CONT], axis=0), axis=1))
                ex, st = receding(acts, a.execute)
                d = np.linalg.norm(np.diff(ex[:, CONT], axis=0), axis=1)
                J["rh_boundary"] += list(d[st[1:]])
                J["rh_ordinary"] += list(d[~st[1:]])
                err = np.linalg.norm(ex[:, CONT] - acts[:, CONT], axis=1)
                E["rh_err_start"] += list(err[st])
                E["rh_err_start_k0"].append(float(err[0]))
                E["rh_err_rest"] += list(err[~st])
                wh = SG.decode(SG.fit(acts))
                lens["pred_vs_true_len_ratio"].append(len(wh) / min(len(acts), SG.MAX_T))
                n = min(len(wh), len(acts))
                J["whole_step"] += list(np.linalg.norm(np.diff(wh[:n, CONT], axis=0), axis=1))
                we = np.linalg.norm(wh[:n, CONT] - acts[:n, CONT], axis=1)
                E["whole_err_first8"] += list(we[:a.execute])
                E["whole_err_rest"] += list(we[a.execute:])
    res = {"jumps": {k: stats(v) for k, v in J.items()}, "errors": {k: stats(v) for k, v in E.items()},
           "length": {k: stats(v) for k, v in lens.items()}, "execute": a.execute, "tasks": a.tasks,
           "episodes": a.episodes}
    print(json.dumps(res, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
