"""Done-check test (Adi, Dec 4; Table 3, no training): can the LLM tell whether a step is done from the final images?

For each saved gate-4 episode (full_system episode dirs with video_*.mp4), take the last video frame (front | wrist,
side by side at LIBERO's 128 px render, as the agent saw it), ask Qwen one direct yes/no question per expected step in a
fresh conversation, and compare with the simulator's answer (steps_true in the gate-4 CSV). Grading only: the simulator
answer is never shown to the model.

    python -m policy.libero.done_check --csv results/parts/fsv2_g4_oracle_home_t0.csv ... \
        --epdirs $SCR/full_system_v2/g4_oracle_home_t0 ... --out results/parts/donecheck_g4_oracle.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

QUESTIONS = {0: ["Is the alphabet soup can inside the basket?", "Is the tomato sauce bottle inside the basket?"],
             2: ["Is the stove turned on?", "Is the moka pot on the stove?"],
             3: ["Is the black bowl inside the bottom drawer of the cabinet?",
                 "Is the bottom drawer of the cabinet fully closed?"]}
PROMPT = ("These are the final images from a robot's front camera (left half) and wrist camera (right half). "
          "Answer the question about the scene with one JSON object only: {{\"answer\": \"yes\"}} or "
          "{{\"answer\": \"no\"}}.\nQuestion: {q}")


def last_frame(video: Path) -> np.ndarray:
    import imageio.v3 as iio
    return np.asarray(iio.imread(video))[-1]


def split_views(frame: np.ndarray) -> list[np.ndarray]:
    """The video frame is the front and wrist views side by side; return them separately."""
    w = frame.shape[1] // 2
    return [frame[:, :w], frame[:, w:]]


def parse_answer(text: str) -> int | None:
    from policy.commander.open_model import parse_json
    try:
        r = parse_json(text)
        a = str(r.get("answer", "")).strip().lower()
    except Exception:
        a = text.strip().lower()
    if a.startswith("yes"):
        return 1
    if a.startswith("no"):
        return 0
    return None


def load_rows(paths_: list[str]) -> dict:
    """(task, scene) -> row; a requeued job appends rows again, keep the last one per scene."""
    rows = {}
    for p in paths_:
        for r in csv.DictReader(open(p)):
            rows[(int(r["task"]), int(r["scene"]))] = r
    return rows


def main() -> None:
    from policy.commander.open_model import Chat, png_b64, server_url
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--epdirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--model", default="Qwen3.8-Flash-Next")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--size", type=int, default=256, help="each view is resized to this before sending (agent: 256)")
    ap.add_argument("--log", default="")
    ap.add_argument("--full-res", type=int, default=0, help="use the episode's final_<cam>_<N>.png (full_system "
                    "--final-size N) instead of the last 128 px video frame; send them at --size")
    a = ap.parse_args()
    rows = load_rows(a.csv)
    chat = Chat(url=server_url(a.url), model=a.model, max_tokens=a.max_tokens, timeout=600,
                log_path=Path(a.log or Path(a.out).with_suffix(".calls.jsonl")),
                api_key=os.environ.get(a.api_key_env, "") if a.api_key_env else "", json_schema=None, extra={},
                retries=50, retry_budget_s=600.0)
    cols = ["res", "task", "scene", "q", "question", "sim", "llm", "agree", "raw", "episode_success", "agent_claimed_success",
            "model", "prompt_tokens", "completion_tokens"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    f = open(a.out, "w", newline="")
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for (task, scene), r in sorted(rows.items()):
        vids = [v for d in a.epdirs for v in sorted(Path(d, f"ep_t{task}_s{scene}").glob("video_*.mp4"))]
        if not vids:
            print("no video", task, scene, flush=True)
            continue
        if a.full_res:
            import imageio.v3 as iio
            ed = vids[0].parent
            views = [np.asarray(iio.imread(ed / f"final_{c}_{a.full_res}.png"))[..., :3]
                     for c in ("agentview", "robot0_eye_in_hand")]
        else:
            views = split_views(last_frame(vids[0]))
        truth = json.loads(r["steps_true"])
        for qi, q in enumerate(QUESTIONS[task]):
            parts = [{"type": "text", "text": PROMPT.format(q=q)}]
            for name, im in zip(("front camera", "wrist camera"), views):
                parts.append({"type": "text", "text": name + ":"})
                parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(im, a.size)}})
            t0 = time.time()
            p0, c0 = chat.prompt_tokens, chat.completion_tokens
            text = chat([{"role": "user", "content": parts}])
            ans = parse_answer(text)
            sim_ans = int(bool(truth[qi]))
            row = dict(res=a.full_res or 128, task=task, scene=scene, q=qi, question=q, sim=sim_ans, llm=ans,
                       agree=None if ans is None else int(ans == sim_ans), raw=text[:200].replace("\n", " "),
                       episode_success=r["success"], agent_claimed_success=r.get("agent_claimed_success", ""), model=a.model,
                       prompt_tokens=chat.prompt_tokens - p0, completion_tokens=chat.completion_tokens - c0)
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row[k] for k in ("task", "scene", "q", "sim", "llm")}), round(time.time() - t0, 1), flush=True)
    f.close()


if __name__ == "__main__":
    main()
