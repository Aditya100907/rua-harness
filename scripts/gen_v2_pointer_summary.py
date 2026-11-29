"""gen_v2 held-out val (split v2, PickPlaceCounterToCabinet, 35 scenes): perfect points, 1/3/5 cm error, pointer_v1
points (with and without the object name), and the full system (Flash-Next + canonical words + pointer_v1).
Reads results/ only. Usage: python scripts/gen_v2_pointer_summary.py"""
import csv
import glob
import math
import statistics as st

T = "PickPlaceCounterToCabinet"
RUNS = [("gen_v2_points_2d_nd30", "nd30 s0"), ("gen_v2_points_2d_nd30_seed1", "nd30 s1"),
        ("gen_v2_points_2d_nd30_seed2", "nd30 s2"), ("gen_v2_points_2d_nd0", "nd0"), ("gen_v2_sentence", "sentence")]


def rows(pat):
    fs = sorted(glob.glob(f"results/{pat}"))
    return list(csv.DictReader(open(fs[-1]))) if fs else None


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h)), round(100 * (c + h))


def cell(r):
    if r is None:
        return None
    return sum(int(x["success"]) for x in r), len(r)


COND = {
    "seen": f"*_policy_only_{{run}}_20000_{T}.csv",
    "perfect": f"*_policy_only_{{run}}_20000_heldoutval_{T}.csv",
    "+1 cm": f"*_policy_only_{{run}}_20000_heldoutval_err1_{T}.csv",
    "+3 cm": f"*_policy_only_{{run}}_20000_heldoutval_err3_{T}.csv",
    "+5 cm": f"*_policy_only_{{run}}_20000_heldoutval_err5_{T}.csv",
    "no name": f"*_policy_only_{{run}}_20000_heldoutval_noname_{T}.csv",
    "pointer": f"*_policy_only_{{run}}_20000_heldoutval_pointer_{T}.csv",
    "pointer, no name": f"*_policy_only_{{run}}_20000_heldoutval_noname_pointer_{T}.csv",
    "full system": f"*_agent_plus_policy_vlm_flashycrc_heldoutval_{{run}}_20000_canon*_{T}.csv",
}

tab, errs = {}, {}
for run, lab in RUNS:
    for c, pat in COND.items():
        r = rows(pat.format(run=run))
        if r is not None and c == "full system":
            r = [x for x in r if x.get("demo_episode", "") != ""] or r
        tab[(lab, c)] = cell(r)
        if r and c in ("pointer", "pointer, no name", "full system"):
            errs[(lab, c)] = [float(x["grasp_err_cm"]) for x in r if x.get("grasp_err_cm") not in ("", None)]
            if c == "full system":
                errs[(lab, "fs_llm")] = (st.mean(float(x["llm_calls"]) for x in r),
                                         st.mean(float(x["input_tokens"]) for x in r),
                                         st.mean(float(x["output_tokens"]) for x in r),
                                         st.mean(float(x["seconds"]) for x in r),
                                         sum(1 for x in r if str(x.get("agent_status", "")).startswith("llm_error")))

pool = {"nd30 pooled": ["nd30 s0", "nd30 s1", "nd30 s2"]}
for p, labs in pool.items():
    for c in COND:
        cs = [tab[(l, c)] for l in labs]
        tab[(p, c)] = None if any(x is None for x in cs) else (sum(x[0] for x in cs), sum(x[1] for x in cs))
        if c in ("pointer", "pointer, no name", "full system"):
            errs[(p, c)] = sum((errs.get((l, c), []) for l in labs), [])

order = ["nd30 pooled", "nd30 s0", "nd30 s1", "nd30 s2", "nd0", "sentence"]
cols = list(COND)
print("| run | " + " | ".join(cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for lab in order:
    out = []
    for c in cols:
        x = tab.get((lab, c))
        if x is None:
            out.append("-")
            continue
        k, n = x
        lo, hi = wilson(k, n)
        out.append(f"{k}/{n} [{lo}, {hi}]")
    print(f"| {lab} | " + " | ".join(out) + " |")

print("\nRatio held-out / seen (success rates):")
for lab in order:
    s = tab.get((lab, "seen"))
    line = []
    for c in ("perfect", "pointer", "pointer, no name", "full system"):
        x = tab.get((lab, c))
        if s and x:
            line.append(f"{c} {(x[0] / x[1]) / (s[0] / s[1]):.2f}")
    print(f"  {lab}: " + ", ".join(line))

print("\nPointer grasp error (cm, first command; grading only):")
for k, v in errs.items():
    if k[1] == "fs_llm":
        print(f"  {k[0]} full system per episode: {v[0]:.1f} LLM calls, {v[1] / 1000:.1f}k in / {v[2] / 1000:.2f}k out "
              f"tokens, {v[3]:.0f} s wall, {v[4]} LLM errors")
        continue
    if v:
        s = sorted(v)
        print(f"  {k[0]:12s} {k[1]:17s} n={len(v)} median {st.median(v):.1f}, under 3 cm {sum(e < 3 for e in v)}/{len(v)}, "
              f"over 10 cm {sum(e > 10 for e in v)}/{len(v)}, p90 {s[int(0.9 * (len(s) - 1))]:.1f}")
