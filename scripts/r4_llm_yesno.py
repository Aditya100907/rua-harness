"""R4 LLM yes/no signal (research file 411), offline on the step traces of `full_system_robocasa step --trace`.

After each chunk the agent's model (same local endpoint and model as the chain agent) gets the front and wrist
images and "Is the step '<step text>' complete? Answer yes or no." Done = two consecutive yes; the signal fires
at the env step of the second yes. Questions stop once it fires (later answers cannot change false or missed done).
Images: the trace keeps half-size frames (128 px per camera), upsampled to the agent's 256 px; the live agent
sees native 256 px images, so this is a slightly harder read than live (stated with the result).

Writes one JSON line per step (fire step, answers, false/missed done from scripts/r4_signals.score) and prints
the totals per step type. Kill rule (411): false done over 25% on the first 100 labelled steps stops this arm.

    python scripts/r4_llm_yesno.py DIR [DIR ...] --out r4_llm.jsonl
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_spec = importlib.util.spec_from_file_location("r4", Path(__file__).with_name("r4_signals.py"))
r4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r4)

QUESTION = "Is the step '{s}' complete? Answer yes or no."


def is_yes(reply: str) -> bool:
    t = (reply or "").strip().lower()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    return t.startswith("yes")


def first_two_yes(answers: list[bool]) -> int | None:
    """Index of the second of the first two consecutive yes answers, else None."""
    for i in range(1, len(answers)):
        if answers[i] and answers[i - 1]:
            return i
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--model", default="Qwen3.8-Flash-Next")
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    from policy.commander.open_model import Chat, png_b64, server_url
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["file"] for x in open(a.out) if x.strip()}
    chat = Chat(url=server_url(a.url), model=a.model, max_tokens=a.max_tokens, timeout=600,
                log_path=Path(a.out).with_suffix(".calls.jsonl"), api_key=os.environ.get("OPENAI_API_KEY", ""),
                json_schema=None, extra={}, retries=50, retry_budget_s=600.0)
    files = sorted(f for d in a.dirs for f in glob.glob(os.path.join(d, "trace_step*.npz")))
    out = open(a.out, "a")
    for f in files:
        name = os.path.basename(f)
        if name in done:
            continue
        z = np.load(f, allow_pickle=False)
        sent, img, img_t, flag = str(z["sentence"]), z["img"], z["img_t"], z["flag"]
        answers, fire = [], None
        for k in range(len(img)):
            h, w = img[k].shape[:2]
            parts = [{"type": "text", "text": QUESTION.format(s=sent.rstrip("."))}]
            for cam, im in (("front camera", img[k][:, :w // 2]), ("wrist camera", img[k][:, w // 2:])):
                parts += [{"type": "text", "text": cam + ":"},
                          {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(im, 256)}}]
            answers.append(is_yes(chat([{"role": "user", "content": parts}])))
            i = first_two_yes(answers)
            if i is not None:
                # the answer at chunk i is about the image taken before that chunk ran: fire at that env step
                fire = int(img_t[i])
                break
        s = r4.score(flag, fire)
        row = {"file": name, "task": str(z["task"]), "type": r4.step_type(str(z["task"])), "fire": fire,
               "n_asked": len(answers), "answers": answers, "len": int(len(flag)), **s}
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(json.dumps({k: row[k] for k in ("file", "type", "fire", "n_asked", "false_done", "missed_done")}),
              flush=True)
    rows = [json.loads(x) for x in open(a.out) if x.strip()]
    by = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        for t in (r["type"], "all"):
            by[t][0] += 1
            by[t][1] += r["false_done"]
            by[t][2] += r["missed_done"]
    for t, (n, fd, md) in sorted(by.items()):
        print(f"LLM_YESNO {t} n={n} false_done {fd}/{n}={fd / n:.0%} missed_done {md}/{n}={md / n:.0%}")


if __name__ == "__main__":
    main()
