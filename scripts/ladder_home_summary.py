"""Compare ways of resetting between ladder steps (policy/ladder.py home modes) on the same scenes.

    python scripts/ladder_home_summary.py results/parts/ladder_sentence_all18_300k \
        results/parts/ladder_sentence_all18_300k_jb [--merge]

The first dir is the reference (alone1-3, gated, the first gated_home run, labelled gated_home@1); the second
holds the new cells (gated_home rerun with joint logging, gated_home_joint, gated_home_base_oracle).
Scenes: per chain, the seeds valid in every cell of both dirs. For each mode: step 2 and 3 given the previous
step passed, step 2 alone on the same scenes (paired), full chain completion, homing cost and cap hits, joint
distance (rad, norm over 7 arm joints) to the next task's demo median initial joints before homing and at the
step's start, and the step fixture's offset (forward/left m, relative yaw deg) at the step's start.
With --merge, writes results/<date>_policy_only_ladder_<note of dir 2>_<chain>_<mode>.csv for the new cells.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import math
import os
import statistics as stt
from collections import defaultdict
from pathlib import Path

MODES = ["gated", "gated_home@1", "gated_home", "gated_home_joint", "gated_home_base_oracle", "gated_home_base_seen",
         "gated_home_base_oracle2", "gated_home_base_seen2", "gated_home_base_map"]


def wilson(k, n, z=1.96):
    if n == 0:
        return "-"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {100 * p:.0f}% [{100 * max(0, c - h):.0f}, {100 * min(1, c + h):.0f}]"


def ints(s):
    return [int(x) for x in s.split(",")] if s else []


def vals(s, sep=","):
    out = []
    for x in (s or "").split(sep):
        try:
            out.append(float(x))
        except ValueError:
            out.append(float("nan"))
    return out if s else []


def sign_p(lost, gained):
    n = lost + gained
    if n == 0:
        return 1.0
    k = min(lost, gained)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def med(xs):
    xs = [x for x in xs if x == x]
    return f"{stt.median(xs):.2f}" if xs else "-"


def load(d, tag=""):
    cells = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(d, "*_shard*.csv"))):
        for r in csv.DictReader(open(f)):
            cells[(r["task"].replace("ladder_", ""), r["mode"] + tag)][int(r["seed"])] = r
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new", nargs="+", help="dirs with new cells; a later dir adds modes (e.g. _seen)")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    ref = load(a.ref)
    cells = {k: v for k, v in ref.items() if k[1] != "gated_home"}
    cells.update({(c, "gated_home@1"): v for (c, m), v in ref.items() if m == "gated_home"})
    notes = {}
    for d in a.new:
        new = load(d)
        cells.update(new)
        notes.update({m: Path(d).name.replace("ladder_", "") for _, m in new})
    pooled = defaultdict(lambda: defaultdict(int))
    for chain in sorted({c for c, _ in cells}):
        modes = {m: rows for (c, m), rows in cells.items() if c == chain}
        valid = set.intersection(*[{s for s, r in rows.items() if r["valid"] == "1"} for rows in modes.values()])
        invalid = set().union(*[{s for s, r in rows.items() if r["valid"] == "0"} for rows in modes.values()])
        seeds = sorted(valid - invalid)
        print(f"\n## chain {chain}: {len(seeds)} scenes; cells {sorted(modes)}")
        al2 = {s: ints(modes["alone2"][s]["step_success"])[0] for s in seeds} if "alone2" in modes else {}
        al3 = {s: ints(modes["alone3"][s]["step_success"])[0] for s in seeds} if "alone3" in modes else {}
        print(f"alone: step2 {wilson(sum(al2.values()), len(al2))}, step3 {wilson(sum(al3.values()), len(al3))}")
        print("| mode | step 1 | step 2 given 1 passed | step 2 alone, same scenes | paired lost/gained (p) "
              "| step 3 given 2 passed | step 3 alone, same scenes | all 3 steps | home cost step 2 median steps "
              "(cap hits) | joint dist step 2 before home -> at start | joint dist step 3 at start "
              "| step 2 cart err cm median |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m in MODES:
            if m not in modes:
                continue
            rows = [modes[m][s] for s in seeds]
            ss = [ints(r["step_success"]) for r in rows]
            p1 = [r for r, x in zip(rows, ss) if x and x[0]]
            s2 = [x[1] for x in ss if len(x) > 1]
            same = [al2[int(r["seed"])] for r in p1]
            lost = sum(1 for r in p1 if al2[int(r["seed"])] and not ints(r["step_success"])[1])
            gained = sum(1 for r in p1 if not al2[int(r["seed"])] and ints(r["step_success"])[1])
            p2 = [r for r, x in zip(rows, ss) if len(x) > 1 and x[1]]
            s3 = [x[2] for x in ss if len(x) > 2]
            same3 = [al3[int(r["seed"])] for r in p2] if al3 else []
            full = sum(1 for x in ss if len(x) == 3 and all(x))
            hs = [ints(r.get("home_steps", ""))[0] for r in p1 if r.get("home_steps")]
            cap = sum(ints(r["home_cap"])[0] for r in p1 if r.get("home_cap"))
            jpre = [vals(r.get("home_jfrom_rad", ""))[0] for r in p1 if r.get("home_jfrom_rad")]
            jat = [vals(r.get("joint_dist_rad", ""))[1] for r in p1 if len(vals(r.get("joint_dist_rad", ""))) > 1]
            jat3 = [vals(r.get("joint_dist_rad", ""))[2] for r in p2 if len(vals(r.get("joint_dist_rad", ""))) > 2]
            ce = [vals(r.get("home_err_cm", ""))[0] for r in p1 if r.get("home_err_cm")]
            print(f"| {m} | {wilson(len(p1), len(rows))} | {wilson(sum(s2), len(s2))} | {wilson(sum(same), len(same))} "
                  f"| {lost}/{gained} ({sign_p(lost, gained):.2f}) | {wilson(sum(s3), len(s3))} "
                  f"| {wilson(sum(same3), len(same3))} | {wilson(full, len(rows))} "
                  f"| {med(hs) if hs else '-'} ({cap}/{len(hs)}) | {med(jpre)} -> {med(jat)} | {med(jat3)} | {med(ce)} |")
            P = pooled[m]
            P["n"] += len(rows); P["p1"] += len(p1); P["s2"] += sum(s2); P["n2"] += len(s2); P["same"] += sum(same)
            P["lost"] += lost; P["gained"] += gained; P["s3"] += sum(s3); P["n3"] += len(s3); P["full"] += full
            P["same3"] += sum(same3); P["n_same3"] += len(same3)
            P["cap"] += cap; P["nh"] += len(hs)
            P.setdefault("hs", []); P["hs"] += hs
            P.setdefault("jpre", []); P["jpre"] += jpre
            P.setdefault("jat", []); P["jat"] += jat
            if m.startswith("gated_home") and rows and rows[0].get("home_cap") is not None:
                c3 = [ints(r["home_cap"])[1] for r in p2 if len(ints(r.get("home_cap", ""))) > 1]
                P["cap3"] += sum(c3); P["nh3"] += len(c3)
            if args_merge(a) and m in notes and m != "gated_home@1" and rows:
                out = Path("results") / f"{dt.date.today()}_policy_only_ladder_{notes[m]}_{chain}_{m}.csv"
                w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
        st1 = [vals(modes[m][s].get("joint_dist_rad", ""))[0] for m in ("gated_home", "gated_home_joint")
               if m in modes for s in seeds if modes[m][s].get("joint_dist_rad")]
        print(f"joint dist at step 1 start (stock reset vs step-1 task demo median), median {med(st1)} rad")
        for om in ("gated_home_base_oracle", "gated_home_base_oracle2"):
            if om not in modes:
                continue
            rows = [modes[om][s] for s in seeds]
            for k in (1, 2):
                rs = [r for r in rows if len(ints(r["step_success"])) > k]
                navs = [r for r in rs if r.get("nav_steps") and len(r["nav_steps"].split(",")) >= k
                        and r["nav_steps"].split(",")[k - 1] not in ("0", "")]
                if not navs:
                    continue
                ns = [int(r["nav_steps"].split(",")[k - 1]) for r in navs]
                why = defaultdict(int)
                for r in navs:
                    why[r["nav_reason"].split(",")[k - 1]] += 1
                err = [vals(r["nav_err_m"])[k - 1] for r in navs]
                offs = [r["fixture_off"].split(";")[k] for r in navs]
                print(f"  {om} drive before step {k + 1}: n={len(navs)}, nav steps median {med(ns)}, "
                      f"reasons {dict(why)}, final goal err m median {med(err)}; offsets at step start "
                      f"(fwd/left/yaw) e.g. {offs[:4]}; goal {navs[0]['off_goal'].split(',')[k - 1]}")
        if "gated_home_base_map" in modes:            # map accuracy at the chain start (graded, every mapped step)
            rows = [modes["gated_home_base_map"][s] for s in seeds]
            items = []
            for r in rows:
                cols = {c: r.get(f"map_{c}", "").split(",") for c in ("found", "fx_ok", "err_cm", "err_deg", "fx_cm")}
                for k, fnd in enumerate(cols["found"]):
                    if fnd not in ("-", ""):
                        items.append((k, int(fnd), int(cols["fx_ok"][k] or 0), cols["err_cm"][k], cols["err_deg"][k]))
            ms = [int(r.get("map_steps") or 0) for r in rows]
            for k in sorted({i[0] for i in items}):
                q = [i for i in items if i[0] == k]
                fo = [i for i in q if i[1]]
                ge = [float(i[3]) for i in fo]
                gd = [float(i[4]) for i in fo]
                ok = [i for i in fo if i[2]]
                print(f"  map at start, step {k + 1} fixture: found {len(fo)}/{len(q)}, right fixture {len(ok)}/{len(q)}; "
                      f"goal vs oracle2 median {med(ge)} cm / {med(gd)} deg (right fixture: "
                      f"{med([float(i[3]) for i in ok])} cm / {med([float(i[4]) for i in ok])} deg), within 10 cm and "
                      f"10 deg {sum(1 for x, y in zip(ge, gd) if x <= 10 and y <= 10)}/{len(ge)}")
            print(f"  map look-around steps (charged to step 1): median {med(ms)}, > 0 in {sum(1 for x in ms if x)}/"
                  f"{len(ms)}, max {max(ms) if ms else '-'}")
        for sm in ("gated_home_base_seen", "gated_home_base_seen2", "gated_home_base_map"):
            if sm not in modes:
                continue
            rows = [modes[sm][s] for s in seeds]
            for k in (1, 2):
                rs = [r for r in rows if len(ints(r["step_success"])) > k
                      and len(r.get("nav_reason", "").split(",")) >= k and r["nav_reason"].split(",")[k - 1] != "-"]
                if not rs:
                    continue
                col = lambda r, c: r.get(c, "").split(",")[k - 1] if len(r.get(c, "").split(",")) >= k else ""
                why = defaultdict(int)
                for r in rs:
                    why[col(r, "nav_reason")] += 1
                fl = lambda c: [float(col(r, c)) for r in rs if col(r, c) not in ("", "-")]
                ge, gd = fl("goal_err_cm"), fl("goal_err_deg")
                within = sum(1 for x, y in zip(ge, gd) if x <= 10 and y <= 10)
                fo = [r["fixture_off"].split(";")[k] for r in rs if len(r.get("fixture_off", "").split(";")) > k]
                ahead = sum(1 for x in fo if x and x != "-" and abs(float(x.split("/")[1])) < 0.2)
                sfx = fl("seen_fx_cm")
                print(f"  {sm} before step {k + 1}: target fixture ahead (|left| < 0.2 m) at step start "
                      f"{ahead}/{len(fo)}; seen point to target fixture centre median {med(sfx)} cm "
                      f"(<= 30 cm {sum(1 for x in sfx if x <= 30)}/{len(sfx)}); candidates median {med(fl('n_cands'))}, "
                      f"chosen not the top peak {sum(1 for x in fl('rank') if x > 0)}/{len(fl('rank'))}")
                print(f"  {sm} before step {k + 1}: n={len(rs)}, reasons {dict(why)}, search steps median "
                      f"{med(fl('search_steps'))} (searched {sum(1 for x in fl('search_steps') if x > 0)}), "
                      f"looks median {med(fl('looks'))}, nav steps median {med(fl('nav_steps'))}, "
                      f"goal err vs oracle median {med(ge)} cm / {med(gd)} deg (within 10 cm and 10 deg "
                      f"{within}/{len(ge)}), facing from plane {sum(fl('facing_ok')):.0f}/{len(fl('facing_ok'))}, "
                      f"refined {sum(fl('refined')):.0f}, cams {dict((c, sum(1 for r in rs if col(r, 'seen_cam') == c)) for c in ('left', 'right', 'wrist'))}")
            g = [modes["gated_home"][s] for s in seeds] if "gated_home" in modes else []
            for k in (1, 2):
                fo = [r["fixture_off"].split(";")[k] for r in g if len(r.get("fixture_off", "").split(";")) > k]
                if fo:
                    print(f"  gated_home fixture offset at step {k + 1} start e.g. {fo[:4]}")
    print("\n## pooled over chains")
    print("| mode | step 2 given 1 passed | step 2 alone, same scenes | paired lost/gained (p) | step 3 given 2 passed "
          "| step 3 alone, same scenes | all 3 steps | home steps median step 2 | cap hits step 2 / step 3 "
          "| joint dist step 2 before -> at start (median rad) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in MODES:
        if m not in pooled:
            continue
        P = pooled[m]
        print(f"| {m} | {wilson(P['s2'], P['n2'])} | {wilson(P['same'], P['p1'])} | {P['lost']}/{P['gained']} "
              f"({sign_p(P['lost'], P['gained']):.2f}) | {wilson(P['s3'], P['n3'])} | {wilson(P['same3'], P['n_same3'])} "
              f"| {wilson(P['full'], P['n'])} | {med(P.get('hs', []))} | {P['cap']}/{P['nh']} / {P['cap3']}/{P['nh3']} "
              f"| {med(P.get('jpre', []))} -> {med(P.get('jat', []))} |")


def args_merge(a):
    return a.merge


if __name__ == "__main__":
    main()
