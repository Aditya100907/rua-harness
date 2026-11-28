"""Smoke test for a vLLM chat server (docs/vlm_commander.md): one image + text request with a tool, one
commander-style structured-output request, and one long free generation for decode speed.

    python scripts/vlm_smoke.py --url http://<node>:18410 [--model vlm] [--out runs/vlm_smoke_flash.json]

Stdlib plus numpy and PIL (dem env). Prints one JSON line per request and writes all of them to --out.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
import urllib.request


def image_b64(size: int = 512) -> str:
    import numpy as np
    from PIL import Image, ImageDraw
    im = Image.fromarray(np.full((size, size, 3), 200, np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([60, 300, 200, 440], fill=(200, 30, 30))      # red box, lower left
    d.ellipse([330, 120, 450, 240], fill=(30, 60, 200))      # blue ball, upper right
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


TOOL = {"type": "function", "function": {
    "name": "run_skill",
    "description": "Run one robot skill on an object seen in the image.",
    "parameters": {"type": "object", "properties": {
        "skill": {"type": "string", "enum": ["pick", "place", "open", "close", "press"]},
        "object": {"type": "string"},
        "uv": {"type": "array", "items": {"type": "integer"}, "description": "pixel x, y of the object"}},
        "required": ["skill", "object", "uv"]}}}

SCHEMA = {"type": "object", "properties": {
    "thought": {"type": "string"}, "action": {"type": "string", "enum": ["run_skill", "done"]},
    "command": {"type": "object", "properties": {"skill": {"type": "string"}, "object": {"type": "string"},
                                                 "uv": {"type": "array", "items": {"type": "integer"}}},
                "required": ["skill", "object", "uv"]}},
    "required": ["thought", "action", "command"]}


def post(url: str, body: dict, timeout: int = 600) -> tuple[dict, float]:
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out, time.time() - t0


def summary(name: str, out: dict, dt_s: float) -> dict:
    msg = out["choices"][0]["message"]
    u = out.get("usage") or {}
    ct = int(u.get("completion_tokens") or 0)
    return {"test": name, "seconds": round(dt_s, 2), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": ct, "tok_per_s": round(ct / dt_s, 1) if dt_s > 0 else None,
            "finish_reason": out["choices"][0].get("finish_reason"),
            "tool_calls": [{"name": t["function"]["name"], "arguments": t["function"]["arguments"]}
                           for t in (msg.get("tool_calls") or [])],
            "content": (msg.get("content") or "")[:400],
            "reasoning_chars": len(msg.get("reasoning_content") or msg.get("reasoning") or "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="vlm")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    url = a.url.rstrip("/")
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64()}}
    ask = {"type": "text", "text": "You control a robot arm. Pick up the red box. Call run_skill with the "
                                  "box's pixel position in this 512 x 512 image."}
    rows = []
    # 1. warm-up and tool call
    for name in ("tool_call_first", "tool_call_warm"):
        out, dt_s = post(url, {"model": a.model, "messages": [{"role": "user", "content": [img, ask]}],
                               "tools": [TOOL], "tool_choice": "auto", "temperature": 0.0, "max_tokens": 400,
                               "seed": 0})
        rows.append(summary(name, out, dt_s))
    # 2. commander-style structured output (as policy/commander/open_model.py)
    out, dt_s = post(url, {"model": a.model, "messages": [{"role": "user", "content": [img, {
        "type": "text", "text": "Pick up the red box. Answer one JSON object with the command; uv is the "
                                "box's pixel position in this 512 x 512 image."}]}],
        "temperature": 0.0, "max_tokens": 400, "seed": 0,
        "response_format": {"type": "json_schema", "json_schema": {"name": "command", "schema": SCHEMA}}})
    r = summary("json_schema", out, dt_s)
    try:
        json.loads(out["choices"][0]["message"]["content"])
        r["json_ok"] = True
    except Exception:
        r["json_ok"] = False
    rows.append(r)
    # 3. decode speed: long free text, text only
    out, dt_s = post(url, {"model": a.model, "messages": [{"role": "user", "content":
                     "Write a 600-word plain explanation of how a robot arm grasps a mug."}],
                     "temperature": 0.0, "max_tokens": 800, "seed": 0})
    rows.append(summary("decode_800", out, dt_s))
    for r in rows:
        print(json.dumps(r), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
