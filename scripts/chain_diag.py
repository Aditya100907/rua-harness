"""Read the chain diagnostic (policy/full_system_robocasa.py diag; Adi, Dec 21) from its job logs' DIAG lines.

For each chain and step: success from a clean start vs after the policy ran the earlier steps, paired by scene, and
the start state of the step in each mode (hand in the base frame, base yaw, distance from the base to the true
grasp point and to the fixture, pointer grasp/place error, seam drive and homing outcome).

    python scripts/chain_diag.py LOG [LOG ...]
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import defaultdict

import numpy as np


def rows(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        for line in open(p, errors="replace"):
            if line.startswith("DIAG "):
                r = ast.literal_eval(line[5:].strip())
                r["start"] = json.loads(r["start"])
                r["seam"] = json.loads(r["seam"]) if r["seam"] not in ("", "null") else {}
                r["prev_ok"] = json.loads(r["prev_ok"])
                m = {k: float(v) for k, v in re.findall(r"(\w+_err_cm)=([\d.]+)", r["pointer"] or "")}
                r.update(m)
                out.append(r)
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 3) if xs else None


def summary(rs: list[dict]) -> None:
    by = defaultdict(dict)
    for r in rs:
        by[(r["chain"], int(r["step"]), r["task"])].setdefault(r["mode"], {})[int(r["seed"])] = r
    for (chain, k, task), modes in sorted(by.items()):
        print(f"\n== {chain} step {k + 1} ({task})")
        for m in ("clean", "chain"):
            d = modes.get(m, {})
            if not d:
                continue
            v = list(d.values())
            ok = sum(int(x["step_ok"]) for x in v)
            st = [x["start"] for x in v]
            eef = np.array([s["eef_base"] for s in st])
            print(f"  {m:5s} ok {ok}/{len(v)}  grasp_err med {med([x.get('grasp_err_cm') for x in v])} cm  "
                  f"place_err med {med([x.get('place_err_cm') for x in v])} cm  "
                  f"hand(base) med {np.round(np.median(eef, 0), 3).tolist()}  "
                  f"grasp dist med {med([s.get('grasp_true_dist_m') for s in st])} m  "
                  f"fixture dist med {med([s.get('fixture_dist_m') for s in st])} m  "
                  f"nav maxed {sum(1 for x in v if x['seam'].get('nav_reason') == 'max_steps')}  "
                  f"home_err>5cm {sum(1 for x in v if (x['seam'].get('home_err_cm') or 0) > 5)}"
                  + (f"  prev steps ok {sum(all(x['prev_ok']) for x in v)}/{len(v)}" if m == "chain" else ""))
        common = sorted(set(modes.get("clean", {})) & set(modes.get("chain", {})))
        if common:
            a = sum(1 for s in common if modes["clean"][s]["step_ok"] == "1" or modes["clean"][s]["step_ok"] == 1)
            b = sum(1 for s in common if int(modes["chain"][s]["step_ok"]))
            both = sum(1 for s in common if int(modes["clean"][s]["step_ok"]) and int(modes["chain"][s]["step_ok"]))
            print(f"  paired n={len(common)}: clean {a}, chain {b}, both {both}, clean-only {a - both}, "
                  f"chain-only {b - both}")
            for s in common:
                c, h = modes["clean"][s], modes["chain"][s]
                dh = np.linalg.norm(np.array(c["start"]["eef_base"]) - np.array(h["start"]["eef_base"])) * 100
                dyaw = h["start"]["base_yaw_deg"] - c["start"]["base_yaw_deg"]
                dxy = np.linalg.norm(np.array(c["start"]["base_xy"]) - np.array(h["start"]["base_xy"])) * 100
                print(f"    seed {s}: clean {int(c['step_ok'])} chain {int(h['step_ok'])} | hand diff {dh:.1f} cm, "
                      f"base diff {dxy:.1f} cm / {dyaw:+.1f} deg | grasp err {c.get('grasp_err_cm')} vs "
                      f"{h.get('grasp_err_cm')} | place err {c.get('place_err_cm')} vs {h.get('place_err_cm')} | "
                      f"prev {h['prev_ok']} | chain seam nav {h['seam'].get('nav_reason')} "
                      f"{h['seam'].get('nav_err_m')} home {h['seam'].get('home_err_cm')}")


if __name__ == "__main__":
    summary(rows(sys.argv[1:]))
