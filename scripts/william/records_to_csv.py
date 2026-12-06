#!/usr/bin/env python3
"""Turn HexaShell result.json files into the CSV in results/README.md.

Columns, in order: task, episode, seed, success, seconds, llm_calls,
input_tokens, output_tokens, cost_usd, code_commit.

seconds is the record's wall-clock field (episode open through the verdict,
including model time). llm_calls is the record's turn count. Token columns are
tokens.prompt and tokens.completion. cost_usd is 0 because the Yale endpoint
does not bill. episode is seed minus the first seed, so seed 1000 is episode 0,
matching the policy CSVs already in results/.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COLS = [
    "task", "episode", "seed", "success", "seconds", "llm_calls",
    "input_tokens", "output_tokens", "cost_usd", "code_commit",
]
TASKS = ("OpenDrawer", "PickPlaceCounterToCabinet", "TurnOnMicrowave")


def newest(records: Path) -> dict[tuple, dict]:
    found: dict[tuple, tuple[float, dict]] = {}
    for path in records.glob("**/result.json"):
        data = json.loads(path.read_text())
        key = (data.get("task"), data.get("seed"))
        stamp = path.stat().st_mtime
        prev = found.get(key)
        if prev is None or stamp >= prev[0]:
            found[key] = (stamp, data)
    return {key: item[1] for key, item in found.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit-file", type=Path)
    parser.add_argument("--seeds", default="1000-1009")
    args = parser.parse_args()
    first_s, last_s = args.seeds.split("-")
    first, last = int(first_s), int(last_s)
    commit = ""
    if args.commit_file is not None and args.commit_file.exists():
        commit = args.commit_file.read_text().strip()
    by_key = newest(args.records)
    rows = []
    missing = []
    for task in TASKS:
        for seed in range(first, last + 1):
            data = by_key.get((task, seed))
            if data is None:
                missing.append(f"{task} {seed}")
                continue
            tokens = data.get("tokens") or {}
            rows.append({
                "task": task,
                "episode": seed - first,
                "seed": seed,
                "success": int(bool(data.get("success"))),
                "seconds": data.get("seconds"),
                "llm_calls": data.get("turns"),
                "input_tokens": tokens.get("prompt", 0),
                "output_tokens": tokens.get("completion", 0),
                "cost_usd": 0,
                "code_commit": commit,
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    if missing:
        print(f"missing {len(missing)}: {', '.join(missing)}")


if __name__ == "__main__":
    main()
