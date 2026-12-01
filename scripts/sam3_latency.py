"""Time SAM 3 calls against a running HexaShell SAM 3 service (services/sam3_server.py).

For each picture: one upload (the image encode, the slow part), then two text prompts and one point prompt
on the cached picture (one segment call each, as the agent's tools make them). Prints each time and the
median per kind. Used to compare SAM 3 on CPU (our HexaShell runs) with SAM 3 on a GPU (William's).

    python scripts/sam3_latency.py --url http://127.0.0.1:18400 --hx $HX --frames 'results/.../pictures/*.jpg'
"""

from __future__ import annotations

import argparse
import glob
import statistics
import sys
import time

import numpy as np
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--hx", required=True, help="HexaShell folder (for hexashell.vision.sam3_client)")
    ap.add_argument("--frames", required=True, help="glob of RGB pictures (e.g. an episode's pictures/*.jpg)")
    ap.add_argument("--n", type=int, default=6, help="pictures to use")
    args = ap.parse_args()
    sys.path.insert(0, args.hx)
    from hexashell.vision.sam3_client import Sam3Client

    paths = sorted(glob.glob(args.frames))[: args.n]
    if not paths:
        sys.exit(f"no pictures match {args.frames}")
    sam = Sam3Client(args.url, timeout_s=600.0)
    print("health:", sam.health())
    times: dict[str, list[float]] = {"upload_encode": [], "segment_text": [], "segment_points": []}
    for path in paths:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        h, w = rgb.shape[:2]
        t = time.perf_counter(); sam.upload(rgb); times["upload_encode"].append(time.perf_counter() - t)
        for text in ("drawer", "drawer handle"):
            t = time.perf_counter(); sam.segment(rgb, text=text); times["segment_text"].append(time.perf_counter() - t)
        t = time.perf_counter(); sam.segment(rgb, points=[(w / 2, h / 2)])
        times["segment_points"].append(time.perf_counter() - t)
        print(f"{path.rsplit('/', 1)[-1]} {w}x{h}: encode {times['upload_encode'][-1]:.2f}s, "
              f"text {times['segment_text'][-2]:.2f}s {times['segment_text'][-1]:.2f}s, "
              f"points {times['segment_points'][-1]:.2f}s")
    for kind, v in times.items():
        print(f"{kind}: n={len(v)} median={statistics.median(v):.3f}s max={max(v):.3f}s")
    # the agent's first call on a new picture pays encode + segment
    first = [e + s for e, s in zip(times["upload_encode"], times["segment_text"][::2])]
    print(f"first_call_on_new_picture: median={statistics.median(first):.3f}s max={max(first):.3f}s")


if __name__ == "__main__":
    main()
