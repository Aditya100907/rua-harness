"""run_skill inside HexaShell vs policy/eval.py on the same seeds (docs/system_benchmark.md).

    python -m policy.hexashell_run_skill_check ours-first --ckpt CKPT --task OpenDrawer --seeds 1000 ... --out DIR
    python -m policy.hexashell_run_skill_check summarize --runs runs.jsonl --ours policy_only.csv --dumps DIR --out X.csv

`ours-first`: the first obs policy/eval.py would feed the policy for each seed (images in the checkpoint's
cameras at 256, dataset orientation, and the 16-number state), saved as ours_<task>_s<seed>.npz next to the
hexa_*.npz files that policy/hexashell_tool/casa.py writes with $RUA_SKILL_DUMP.
`summarize`: one row per seed (HexaShell record: success, steps, wall seconds; run_skill events; policy alone:
success, steps), the first-obs differences, and a results CSV in the columns of results/README.md.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def ours_first(args) -> None:
    from policy import paths, sim
    cfg = json.loads((Path(args.ckpt).parent / "config.json").read_text())
    cams = list(cfg.get("cams") or ["left", "right"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = sim.make_env(paths.task_dir(args.task), cams=sorted(set(cams) | {"left", "right"}), size=256)
    for seed in args.seeds:
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        m = env.get_ep_meta()
        np.savez_compressed(out / f"ours_{args.task}_s{seed}.npz", images=sim.images(obs, cams), state=sim.state16(obs),
                            cams=np.array(cams), layout=int(env.layout_id), style=int(env.style_id),
                            lang=str(m.get("lang", "")))
        print(seed, env.layout_id, env.style_id, m.get("lang"), flush=True)
    env.close()


def _events(record: Path) -> list[dict]:
    f = record / "events.jsonl"
    if not f.exists():
        return []
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]


def summarize(args) -> None:
    from policy import paths
    ours = {}
    if args.ours and Path(args.ours).exists():
        for r in csv.DictReader(open(args.ours)):
            ours[int(r["seed"])] = r
    rows = []
    for line in Path(args.runs).read_text().splitlines():
        if not line.strip().startswith("{"):
            continue
        run = json.loads(line)
        rec = Path(run["record"])
        res = json.loads((rec / "result.json").read_text()) if (rec / "result.json").exists() else {}
        seed = int(res.get("seed", run.get("seed")))
        task = res.get("task", run.get("task"))
        skills = [e for e in _events(rec) if e.get("kind") == "run_skill"]
        row = {"task": task, "seed": seed, "hexa_success": int(bool(res.get("success"))), "hexa_steps": res.get("step"),
               "hexa_wall_s": res.get("seconds"), "hexa_open_s": res.get("open_s"), "skill_calls": len(skills),
               "skill_steps": sum(int(e.get("steps") or 0) for e in skills),
               "skill_wall_s": round(sum(float(e.get("wall_s") or 0) for e in skills), 1),
               "skill_model_s": round(sum(float(e.get("model_s") or 0) for e in skills), 1),
               "words": skills[0].get("words") if skills else "", "end": res.get("end"),
               "layout": res.get("layout_id"), "errors": "; ".join(res.get("errors") or [])[:200],
               "record": str(rec)}
        o = ours.get(seed)
        if o:
            row.update(ours_success=int(o["success"]), ours_steps=int(o["steps"]), ours_instruction=o.get("instruction"))
        d = Path(args.dumps) if args.dumps else None
        if d is not None:
            a, b = d / f"ours_{task}_s{seed}.npz", d / f"hexa_{task}_s{seed}_t0.npz"
            if a.exists() and b.exists():
                za, zb = np.load(a), np.load(b)
                row.update(img_mean_abs_diff=round(float(np.abs(za["images"].astype(int) - zb["images"].astype(int)).mean()), 3),
                           img_max_abs_diff=int(np.abs(za["images"].astype(int) - zb["images"].astype(int)).max()),
                           state_max_abs_diff=float(np.abs(za["state"] - zb["state"]).max()),
                           ours_layout=int(za["layout"]), ours_lang=str(za["lang"]))
        rows.append(row)
    rows.sort(key=lambda r: r["seed"])
    keys = list(dict.fromkeys(k for r in rows for k in r))
    print("| " + " | ".join(k for k in keys if k not in ("record", "errors", "ours_instruction")) + " |")
    for r in rows:
        print("| " + " | ".join(str(r.get(k, "")) for k in keys if k not in ("record", "errors", "ours_instruction")) + " |")
    n = len(rows)
    hs = sum(r["hexa_success"] for r in rows)
    os_ = sum(r.get("ours_success", 0) for r in rows if "ours_success" in r)
    agree = sum(r["hexa_success"] == r.get("ours_success") for r in rows if "ours_success" in r)
    print(f"HexaShell + run_skill: {hs}/{n}; policy/eval.py: {os_}/{sum('ours_success' in r for r in rows)}; "
          f"same outcome on {agree}; same steps on {sum(r.get('hexa_steps') == r.get('ours_steps') for r in rows)}")
    if args.detail:
        with open(args.detail, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    if args.out:   # results/README.md columns; scripted commands (no LLM), so llm_calls and tokens are 0
        commit = paths.code_commit()
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["task", "episode", "seed", "success", "seconds", "llm_calls",
                                              "input_tokens", "output_tokens", "cost_usd", "code_commit", "steps",
                                              "robot_seconds", "skill_calls", "checkpoint", "condition"])
            w.writeheader()
            for i, r in enumerate(rows):
                w.writerow(dict(task=r["task"], episode=i, seed=r["seed"], success=r["hexa_success"],
                                seconds=r["hexa_wall_s"], llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0,
                                code_commit=commit, steps=r["hexa_steps"],
                                robot_seconds=None if r["hexa_steps"] is None else r["hexa_steps"] / 20,
                                skill_calls=r["skill_calls"], checkpoint=args.ckpt or "",
                                condition="hexashell_scripted_run_skill"))
        print("wrote", args.out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ours-first")
    a.add_argument("--ckpt", required=True)
    a.add_argument("--task", required=True)
    a.add_argument("--seeds", type=int, nargs="+", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("summarize")
    b.add_argument("--runs", required=True, help="one JSON line per HexaShell run (what hexashell.benches.run prints)")
    b.add_argument("--ours", default="")
    b.add_argument("--dumps", default="")
    b.add_argument("--ckpt", default="")
    b.add_argument("--detail", default="")
    b.add_argument("--out", default="")
    args = ap.parse_args()
    {"ours-first": ours_first, "summarize": summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
