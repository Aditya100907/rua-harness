"""Timed evaluation: tasks completed per minute, not only success (docs/timed_eval.md).

Two modes.

  extract   HexaShell records -> one results CSV with per-episode timing (standard library only, runs on Bouchet):
            python3 scripts/timed_metrics.py extract --condition NAME --out results/X.csv RECORD_DIR [RECORD_DIR ...]
  summary   all groups -> docs table, results/timed_metrics.md, paper/tables/timed.tex:
            python3 scripts/timed_metrics.py summary [--chunk-s 0.13] [--budget-min 10]

Definitions (per episode; 20 Hz control, so robot seconds = steps / 20):
  robot_s     time the robot moves (steps / 20). A real robot pays this in full.
  llm_s       time waiting for the LLM (sum of request seconds; commander llm_seconds).
  policy_s    policy compute as measured in the run (contended when episodes shared a node).
  policy_clean_s  chunks x clean seconds per chunk (--chunk-s, from the idle-node probe); chunks = policy steps / 8.
  perc_s      perception time (SAM 3 calls) where logged.
  real_s      estimated real-robot episode time = robot_s + llm_s + policy_clean_s + perc_s (policy blocking:
              the robot waits for each chunk; with chunks computed while the last one runs, policy_clean_s -> 0).
  wall_s      measured wall time in the simulator, scene build excluded where it can be separated.
  sim_over_s  wall_s - llm_s - policy_s - perc_s: physics, rendering, sandbox; what a real robot replaces by robot_s.

Throughput, episodes run back to back, failed episodes counted at their full time:
  successes per minute = total successes / total minutes, for each clock (robot, real, wall);
  tasks in B minutes   = B x that rate (renewal-reward expectation; bootstrap 95% interval over episodes).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HZ, EXECUTE = 20.0, 8
STD = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
       "code_commit"]
EXTRA = ["condition", "steps", "robot_seconds", "llm_seconds", "policy_model_s", "skill_steps", "skill_wall_s",
         "chunks", "skill_calls", "sam3_s", "open_s", "gateway_lost_s", "end"]
SMOKE = ["OpenDrawer", "PickPlaceCounterToCabinet", "TurnOnMicrowave"]
ALL18 = ["CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug", "NavigateKitchen", "OpenCabinet",
         "OpenDrawer", "OpenStandMixerHead", "PickPlaceCounterToCabinet", "PickPlaceCounterToStove",
         "PickPlaceDrawerToCounter", "PickPlaceSinkToCounter", "PickPlaceToasterToCounter", "SlideDishwasherRack",
         "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave", "TurnOnSinkFaucet"]


# ---------------------------------------------------------------- extract (HexaShell records, stdlib only)
def extract_record(rec: Path) -> dict:
    r = json.loads((rec / "result.json").read_text())
    llm = pol = skw = sam = 0.0
    sks = chunks = calls = 0
    ev = rec / "events.jsonl"
    if ev.exists():
        for line in ev.open():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            k = e.get("kind")
            if k == "request":
                llm += float(e.get("seconds") or 0)
            elif k == "run_skill":
                calls += 1
                pol += float(e.get("model_s") or 0)
                skw += float(e.get("wall_s") or 0)
                sks += int(e.get("steps") or 0)
                chunks += int(e.get("chunks") or 0)
            elif k == "sam3":
                sam += float(e.get("s") or 0)
    tok = r.get("tokens") or {}
    steps = int(r.get("step") or 0)
    return {"task": r["task"], "seed": r["seed"], "success": int(bool(r.get("success"))),
            "seconds": float(r.get("seconds") or 0), "llm_calls": int(r.get("turns") or 0),
            "input_tokens": int(tok.get("prompt") or 0), "output_tokens": int(tok.get("completion") or 0),
            "cost_usd": 0, "steps": steps, "robot_seconds": steps / HZ, "llm_seconds": round(llm, 2),
            "policy_model_s": round(pol, 2), "skill_steps": sks, "skill_wall_s": round(skw, 2), "chunks": chunks,
            "skill_calls": calls, "sam3_s": round(sam, 2), "open_s": float(r.get("open_s") or 0),
            "gateway_lost_s": float(r.get("gateway_lost_s") or 0), "end": r.get("end")}


def cmd_extract(a):
    newest = {}
    for d in a.dirs:
        for res in Path(d).glob("*/result.json"):
            try:
                r = json.loads(res.read_text())
            except ValueError:
                continue
            key = (r.get("task"), r.get("seed"))
            if key not in newest or res.parent.name > newest[key].name:
                newest[key] = res.parent
    rows = []
    for i, (key, rec) in enumerate(sorted(newest.items())):
        row = extract_record(rec)
        row.update(episode=i, condition=a.condition, code_commit=a.commit)
        rows.append(row)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STD + EXTRA)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in STD + EXTRA})
    print(f"{a.out}: {len(rows)} episodes, {sum(r['success'] for r in rows)} successes")


# ---------------------------------------------------------------- summary
def rd(pattern: str, seeds=None, tasks=None) -> list[dict]:
    """Rows of results/<pattern>; a pattern with {task} is expanded per task (exact file names, so sweep modes
    such as *_20000_err5cm_<Task>.csv are not picked up)."""
    rows = []
    pats = [pattern.format(task=t) for t in tasks] if "{task}" in pattern else [pattern]
    files = sorted({f for q in pats for f in glob.glob(str(ROOT / "results" / q))})
    for f in files:
        for r in csv.DictReader(open(f)):
            if seeds and int(r["seed"]) not in seeds:
                continue
            if tasks and r["task"] not in tasks:
                continue
            rows.append(r)
    return rows


def fnum(x, d=0.0):
    try:
        return float(x) if x not in (None, "") else d
    except ValueError:
        return d


def norm_policy_eval(rows):
    """policy/eval.py rows: seconds excludes env build (includes reset), model_seconds = policy compute."""
    out = []
    for r in rows:
        st = int(fnum(r["steps"]))
        out.append(dict(task=r["task"], success=int(r["success"]), robot_s=st / HZ, llm_s=0.0,
                        policy_s=fnum(r.get("model_seconds")), policy_steps=st, chunks=math.ceil(st / EXECUTE),
                        perc_s=0.0, wall_s=fnum(r["seconds"]), llm_calls=0, tok_in=0, tok_out=0, policy_logged=True))
    return out


def norm_commander(rows):
    """policy/commander rows: all robot motion is the skill; policy compute not logged (estimated from chunks)."""
    out = []
    for r in rows:
        rs = fnum(r["robot_seconds"])
        st = int(round(rs * HZ))
        ns = max(1, int(fnum(r.get("n_skill"), 1)))
        out.append(dict(task=r["task"], success=int(r["success"]), robot_s=rs, llm_s=fnum(r.get("llm_seconds")),
                        policy_s=None, policy_steps=st, chunks=math.ceil(st / EXECUTE) + ns - 1, perc_s=0.0,
                        wall_s=fnum(r["seconds"]), llm_calls=fnum(r["llm_calls"]), tok_in=fnum(r["input_tokens"]),
                        tok_out=fnum(r["output_tokens"]), policy_logged=False))
    return out


def norm_probe(rows):
    """scripts/timed_probe.py rows (one episode at a time): commander rows plus logged policy and pointer time."""
    out = norm_commander(rows)
    for o, r in zip(out, rows):
        o["policy_s"], o["policy_logged"] = fnum(r["policy_model_s"]), True
        o["perc_s"] = fnum(r.get("pointer_s"))       # the pointing model is the perception step here
    return out


def norm_hexashell(rows):
    """scripts/timed_metrics.py extract rows; wall excludes scene open and gateway-lost seconds."""
    out = []
    for r in rows:
        out.append(dict(task=r["task"], success=int(r["success"]), robot_s=fnum(r["robot_seconds"]),
                        llm_s=fnum(r["llm_seconds"]), policy_s=fnum(r["policy_model_s"]),
                        policy_steps=int(fnum(r["skill_steps"])), chunks=int(fnum(r["chunks"])),
                        perc_s=fnum(r["sam3_s"]),
                        wall_s=fnum(r["seconds"]) - fnum(r["open_s"]) - fnum(r["gateway_lost_s"]),
                        llm_calls=fnum(r["llm_calls"]), tok_in=fnum(r["input_tokens"]),
                        tok_out=fnum(r["output_tokens"]), policy_logged=True))
    return out


def groups():
    s20 = set(range(1000, 1020))
    G = []

    def add(key, label, rows, note=""):
        G.append((key, label, rows, note))

    # policy alone, target split
    all18 = rd("*policy_only_fs_mse_sentence_all18_300000_{task}.csv", tasks=ALL18)
    add("pa_all18", "Policy alone, 18 tasks (sentence all18 300k)", norm_policy_eval(all18), "target split, 50 seeds/task")
    add("pa_all18_smoke", "Policy alone, 3 smoke tasks (all18 300k)",
        norm_policy_eval([r for r in all18 if r["task"] in SMOKE]), "target split, 50 seeds/task")
    add("pa_sent20k", "Policy alone, smoke sentence 20k", norm_policy_eval(rd("*policy_only_fs_mse_sentence_20000_{task}.csv", tasks=SMOKE)),
        "target, 100 seeds/task")
    add("pa_sent20k_s20", "Policy alone, smoke sentence 20k, seeds 1000-1019",
        norm_policy_eval(rd("*policy_only_fs_mse_sentence_20000_{task}.csv", seeds=s20, tasks=SMOKE)), "same seeds as full system")
    add("pa_p2_s20", "Policy alone, smoke p2 20k (perfect points), seeds 1000-1019",
        norm_policy_eval(rd("*policy_only_fsc_points_2d_p2_20000_{task}.csv", seeds=s20, tasks=SMOKE)), "perfect commands, same seeds")
    # Diffusion Policy
    add("dp_all18", "Diffusion Policy alone, 18 tasks (300k)", norm_policy_eval(rd("*policy_only_dp_all18_300000_{task}.csv", tasks=ALL18)), "target split")
    add("dp_smoke", "Diffusion Policy alone, smoke 20k (3 seeds)",
        norm_policy_eval(rd("*policy_only_dp_smoke_20000_{task}.csv", tasks=SMOKE) + rd("*policy_only_dp_smoke_seed[12]_20000_{task}.csv", tasks=SMOKE)),
        "target split")
    # rules + SAM 3 (no LLM)
    for ck, lab in (("fs_mse_sentence", "sentence"), ("fs_mse_points_2d", "points_2d")):
        add(f"rules_{ck}", f"Rules + SAM 3 + policy ({lab} 20k)",
            norm_commander(rd(f"*agent_plus_policy_rules_{ck}_20000_{{task}}.csv", tasks=SMOKE)), "no LLM; target, 50 seeds/task")
    # full system and the agent's own commands (Flash-Next commander)
    fl = "*agent_plus_policy_vlm_flashycrc_"
    add("fs_sent_written", "Agent (Flash-Next) + policy, sentence, as written", norm_commander(rd(fl + "fs_mse_sentence_20000_{task}.csv", tasks=SMOKE)), "seeds 1000-1019")
    add("fs_sent_canon", "Full system, sentence (canonical words)", norm_commander(rd(fl + "fs_mse_sentence_20000_canon_{task}.csv", tasks=SMOKE)), "seeds 1000-1019")
    add("fs_p2_written", "Agent (Flash-Next) + policy, p2, as written", norm_commander(rd(fl + "fsc_points_2d_p2_20000_{task}.csv", tasks=SMOKE)), "seeds 1000-1019")
    add("fs_p2_full", "Full system, p2 (canonical + pointer)", norm_commander(rd(fl + "fsc_points_2d_p2_20000_canon_ptr_{task}.csv", tasks=SMOKE)), "seeds 1000-1019")
    # clean probe: one episode at a time, one process, 8 CPUs (policy/slurm/timed_probe.sh)
    for tag, lab in (("all18_300k", "sentence all18 300k"), ("p2_20k", "p2 20k, perfect points")):
        add(f"probe_pa_{tag}", f"Clean probe: policy alone ({lab})",
            norm_policy_eval(rd(f"*timed_probe_policy_only_{tag}.csv")), "seeds 1000-1002, one process")
    add("probe_fs_p2", "Clean probe: full system p2 (canonical + pointer)", norm_probe(rd("*timed_probe_full_system_p2.csv")), "seeds 1000-1001, one process")
    add("probe_fs_sent", "Clean probe: full system sentence (canonical)", norm_probe(rd("*timed_probe_full_system_sentence.csv")), "seeds 1000-1001, one process")
    # HexaShell, pretrain split, seeds 1000-1009
    hx = "*timed_hexashell_*"
    hpa = norm_hexashell(rd(hx + "policy_only*.csv"))
    for r in hpa:
        r["llm_calls"] = 0          # the scripted run_skill cell is not a model call (docs/system_benchmark.md)
    add("hx_pa", "HexaShell: policy alone (scripted run_skill, all18 300k)", hpa, "pretrain, 10 seeds/task")
    add("hx_aa", "HexaShell: agent alone (William)", [], "records not readable from our account")
    for v in ("v2", "v3", "v4"):
        add(f"hx_{v}", f"HexaShell: agent + policy, prompt {v}", norm_hexashell(rd(hx + f"prompt_{v}*.csv")), "pretrain, Flash-Next")
    return G


def metrics(rows, chunk_s, budget):
    n = len(rows)
    if not n:
        return None
    k = sum(r["success"] for r in rows)
    for r in rows:
        r["policy_clean_s"] = r["chunks"] * chunk_s
        r["real_s"] = r["robot_s"] + r["llm_s"] + r["policy_clean_s"] + r["perc_s"]
    S = lambda key: sum(r[key] for r in rows)  # noqa: E731
    succ = [r for r in rows if r["success"]]
    m = dict(n=n, k=k, robot=S("robot_s") / n, llm=S("llm_s") / n, pol_clean=S("policy_clean_s") / n,
             perc=S("perc_s") / n, real=S("real_s") / n, wall=S("wall_s") / n,
             pol_meas=(sum(r["policy_s"] for r in rows) / n) if rows[0]["policy_logged"] else None,
             calls=S("llm_calls") / n, tok_in=S("tok_in") / n, tok_out=S("tok_out") / n,
             tts_robot=(sum(r["robot_s"] for r in succ) / len(succ)) if succ else None,
             tts_real=(sum(r["real_s"] for r in succ) / len(succ)) if succ else None)
    m["sim_over"] = m["wall"] - m["llm"] - (m["pol_meas"] or 0) - m["perc"]
    for clock in ("robot", "real", "wall"):
        key = clock + "_s"
        m[f"spm_{clock}"] = 60 * k / S(key) if S(key) else 0.0
        m[f"wall_per_succ_{clock}"] = S(key) / k if k else None
        rng = random.Random(0)
        bs = []
        for _ in range(1000):
            smp = [rows[rng.randrange(n)] for _ in range(n)]
            t = sum(r[key] for r in smp)
            bs.append(60 * budget * sum(r["success"] for r in smp) / t if t else 0.0)
        bs.sort()
        m[f"ci_{clock}"] = (bs[25], bs[974])
    return m


def fmt(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


def cmd_summary(a):
    G = groups()
    B = a.budget_min
    md = [f"Generated by `scripts/timed_metrics.py summary --chunk-s {a.chunk_s} --budget-min {B}`. Means per episode "
          "in seconds. Tasks in {B} min: expected successes when episodes run back to back for {B} minutes, failures "
          "counted at full time, [bootstrap 95%].".replace("{B}", str(B)), "",
          f"| group | success | robot s | LLM s | policy s (clean est.) | perception s | real s (est.) | sim wall s | sim overhead s | robot s to success | tasks in {B} min, robot clock | tasks in {B} min, real clock (est.) | tasks in {B} min, sim wall clock | LLM calls | tokens in / out |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tex = []
    out = {}
    for key, label, rows, note in G:
        m = metrics(rows, a.chunk_s, B)
        out[key] = m
        if m is None:
            md.append(f"| {label} | not available ({note}) |" + " |" * 14)
            continue
        pol = fmt(m["pol_clean"]) + (f" (run: {fmt(m['pol_meas'])})" if m["pol_meas"] is not None else " (run: not logged)")
        cell = lambda c: f"{B * m['spm_' + c] / 1:.1f} [{m['ci_' + c][0]:.1f}, {m['ci_' + c][1]:.1f}]"  # noqa: E731
        md.append(f"| {label} | {m['k']}/{m['n']} ({100 * m['k'] / m['n']:.0f}%) | {fmt(m['robot'])} | {fmt(m['llm'])} | {pol} | "
                  f"{fmt(m['perc'])} | {fmt(m['real'])} | {fmt(m['wall'])} | {fmt(m['sim_over'])} | {fmt(m['tts_robot'])} | "
                  f"{cell('robot')} | {cell('real')} | {cell('wall')} | {fmt(m['calls'])} | {m['tok_in'] / 1000:.1f}k / {m['tok_out'] / 1000:.1f}k |")
        tex.append(f"{label.replace('_', chr(92) + '_').replace('&', chr(92) + '&')} & {m['k']}/{m['n']} & {m['robot']:.0f} & {m['llm']:.0f} & "
                   f"{m['real']:.0f} & {B * m['spm_robot']:.1f} & {B * m['spm_real']:.1f} \\\\")
    (ROOT / "results" / "timed_metrics.md").write_text("# Timed metrics\n\n" + "\n".join(md) + "\n")
    texs = ("\\begin{tabular}{lcccccc}\n\\toprule\nSystem & Success & Robot s & LLM s & Real s (est.) & "
            f"Tasks / {B} min (robot) & Tasks / {B} min (real est.) \\\\\n\\midrule\n" + "\n".join(tex)
            + "\n\\bottomrule\n\\end{tabular}\n")
    (ROOT / "paper" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "paper" / "tables" / "timed.tex").write_text(texs)
    print("\n".join(md))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("dirs", nargs="+")
    e.add_argument("--condition", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--commit", default="")
    s = sp.add_parser("summary")
    s.add_argument("--chunk-s", type=float, default=0.13, help="clean policy seconds per 8-step chunk (idle-node probe)")
    s.add_argument("--budget-min", type=float, default=10.0)
    s.add_argument("--json", default="")
    a = p.parse_args(argv)
    {"extract": cmd_extract, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
