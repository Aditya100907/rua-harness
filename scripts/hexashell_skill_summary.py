"""Per-condition summary of HexaShell bench records with run_skill (docs/system_benchmark.md).

    python3 scripts/hexashell_skill_summary.py RECORDS_DIR [RECORDS_DIR ...] [--seeds 1000-1009] [--tasks A,B]

For each task and in total: successes / episodes, mean wall seconds, mean LLM calls (the record's turns, as
William's records_to_csv.py), mean prompt and completion tokens, mean run_skill calls per episode, episodes
with at least one call, and the control step at the first call (see first_skill_step). Newest record per (task, seed). Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SKILL = re.compile(r"Skill: \w+ ran (\d+) steps .*?\[(\d+) steps left\]")


def seeds_of(text: str) -> set[int]:
    lo, _, hi = text.partition("-")
    return set(range(int(lo), int(hi or lo) + 1))


def first_skill_step(rec: Path, horizon: int) -> int | None:
    """Control step when the first run_skill started. From the Skill result the model saw: horizon - (skill
    steps + steps left). If the episode ended inside that call there is no result; then every manual step came
    before it, and states.jsonl (one line per manual control step; skill steps are not logged there) gives it.
    (The steps fields in events.jsonl miss some moves, so they are not used.)"""
    hit = first_skill_step_transcript(rec, horizon)
    if hit is not None:
        return hit
    states = rec / "states.jsonl"
    if not states.exists():  # written only once a manual step is taken
        return 0
    return sum(1 for _ in states.open())


def first_skill_step_transcript(rec: Path, horizon: int) -> int | None:
    try:
        msgs = json.loads((rec / "transcript.json").read_text())
    except (OSError, ValueError):
        return None
    for m in msgs:
        if m.get("role") != "tool":
            continue
        hit = SKILL.search(json.dumps(m.get("content")).replace("\\n", "\n"))
        if hit:
            return horizon - int(hit.group(1)) - int(hit.group(2))
    return None


def load(dirs: list[Path], seeds: set[int], tasks: set[str] | None) -> list[dict]:
    newest: dict[tuple, tuple[str, Path, dict]] = {}
    for d in dirs:
        for res in d.glob("*/result.json"):
            r = json.loads(res.read_text())
            if r.get("seed") not in seeds or (tasks and r.get("task") not in tasks):
                continue
            key = (r["task"], r["seed"])
            name = res.parent.name
            if key not in newest or name > newest[key][0]:
                newest[key] = (name, res.parent, r)
    rows = []
    for (task, seed), (_, rec, r) in sorted(newest.items()):
        horizon = int(r.get("step_limit") or 0)
        calls = int((r.get("robot_calls") or {}).get("run_skill", 0))
        tok = r.get("tokens") or {}
        rows.append({"task": task, "seed": seed, "success": bool(r.get("success")), "seconds": float(r.get("seconds") or 0),
                     "llm_calls": int(r.get("turns") or 0), "prompt": int(tok.get("prompt") or 0),
                     "completion": int(tok.get("completion") or 0), "skill_calls": calls,
                     "first_step": first_skill_step(rec, horizon) if calls else None, "end": r.get("end")})
    return rows


def line(name: str, rows: list[dict]) -> str:
    n = len(rows)
    if not n:
        return f"{name}: no episodes"
    mean = lambda k: sum(x[k] for x in rows) / n  # noqa: E731
    firsts = [x["first_step"] for x in rows if x["first_step"] is not None]
    used = sum(1 for x in rows if x["skill_calls"])
    return (f"{name}: {sum(x['success'] for x in rows)}/{n} success, {mean('seconds'):.0f} s, "
            f"{mean('llm_calls'):.1f} LLM calls, {mean('prompt') / 1e3:.0f}k prompt / {mean('completion') / 1e3:.1f}k "
            f"completion tokens, {mean('skill_calls'):.2f} run_skill calls (used in {used}/{n}), first call at step "
            f"{sorted(firsts) if firsts else 'none'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("records", nargs="+", type=Path)
    ap.add_argument("--seeds", default="1000-1009")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--episodes", action="store_true", help="also print one line per episode")
    a = ap.parse_args()
    rows = load(a.records, seeds_of(a.seeds), set(a.tasks.split(",")) if a.tasks else None)
    if a.episodes:
        for x in rows:
            print(json.dumps(x))
    for task in sorted({x["task"] for x in rows}):
        print(line(task, [x for x in rows if x["task"] == task]))
    print(line("all", rows))


if __name__ == "__main__":
    main()
