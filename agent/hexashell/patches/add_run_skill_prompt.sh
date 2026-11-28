#!/bin/bash
# Build prompts/robocasa/03_api.runskill.md from the checkout's own 03_api.md.
# Run from the HexaShell root, after git apply patches/run_skill_stub.patch.
set -euo pipefail
src=prompts/robocasa/03_api.md
dst=prompts/robocasa/03_api.runskill.md
row='| `robot.run_skill(instruction, max_steps)` | hands that sentence to the learned policy for at most `max_steps` control steps (20 Hz), and never past the steps still left. The current policy is a stub: it holds still and stops at that cap. Pictures of left, right and wrist follow. Optional later fields: `skill`, `object`, `target`, `source`, `direction`, `max_seconds` | Skill |'
python3 - "$src" "$dst" "$row" <<'PY'
import pathlib, sys
src, dst, row = sys.argv[1:]
text = pathlib.Path(src).read_text()
needle = "| `robot.wait(n)` | holds everything still for n steps (n <= 400) | Waited |\n"
if needle not in text:
    raise SystemExit(f"wait row not found in {src}")
pathlib.Path(dst).write_text(text.replace(needle, needle + row + "\n", 1))
print(f"wrote {dst}")
PY
