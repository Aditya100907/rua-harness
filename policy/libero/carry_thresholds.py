"""Demo-derived carry done thresholds for LIBERO (research D69, oracle termination for Gates 1-2 only).

From the training demos only (demo index < 50 - holdout): the object-to-place offset (world frame) at the start
of each demo's release segment. Per task: xy_max = p90 of the xy distance + 2 cm; dz range = [p5 - 2 cm, p95 + 2 cm]
of the height offset. Written once to policy/libero/carry_thresholds.json and committed before any re-score; the
evaluation reads it unchanged.

    python -m policy.libero.carry_thresholds --prims-dir DIR --holdout 5 --out policy/libero/carry_thresholds.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("carry_thresholds.json")


def compute(prims_dir: str, holdout: int = 5) -> dict:
    out = {}
    for lf in sorted(Path(prims_dir, "labels").glob("*.json")):
        lab = json.loads(lf.read_text())
        task = lf.stem.replace("__", "/")
        xy, dz = [], []
        for ep, v in lab["episodes"].items():
            if int(ep) >= 50 - holdout:
                continue
            names = [s["name"] for s in v["segments"]]
            if "carry" not in names or "release" not in names:
                continue
            rs = v["segments"][names.index("release")]["start"]
            z = np.load(Path(prims_dir, "traces", task, f"ep_{int(ep):03d}.npz"), allow_pickle=True)
            d = z["target_pos"][rs] - z["place_pos"]
            xy.append(float(np.linalg.norm(d[:2]))); dz.append(float(d[2]))
        if xy:
            out[task] = {"n": len(xy), "xy_max": round(float(np.percentile(xy, 90)) + 0.02, 4),
                         "dz_min": round(float(np.percentile(dz, 5)) - 0.02, 4),
                         "dz_max": round(float(np.percentile(dz, 95)) + 0.02, 4)}
    return out


def load() -> dict:
    return json.loads(FILE.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prims-dir", required=True)
    ap.add_argument("--holdout", type=int, default=5)
    ap.add_argument("--out", default=str(FILE))
    a = ap.parse_args()
    t = compute(a.prims_dir, a.holdout)
    Path(a.out).write_text(json.dumps(t, indent=1, sort_keys=True))
    for k, v in t.items():
        print(k, v)


if __name__ == "__main__":
    main()
