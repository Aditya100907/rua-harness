"""D85 clips: 3 videos per primary label (b1) and per unlabelled sub-count, per setting, each with a sidecar JSON of
the episode's numbers (labels under every aim rule, event step, errors). Reads d85_report.py's JSON.

  python -m policy.d85_clips --report $SCR/d85_report.json --root $SCR/d81 --relabel $SCR/d82_relabel \
      --out $SCR/failure_clips
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
from collections import defaultdict
from pathlib import Path


def video_for(setting: str, eid: str, root: Path, relabel: Path) -> str | None:
    if setting == "robocasa_single":
        v = glob.glob(str(root / "robocasa_single" / eid / "**" / "*.mp4"), recursive=True)
    elif setting == "robocasa_chain":
        ch, s = eid.split("_s")
        v = glob.glob(str(root / "robocasa_chain" / "video" / f"{ch}_seed{s}_*.mp4"))
    elif setting == "libero_p":
        name, i = eid.rsplit("_i", 1)
        v = glob.glob(str(root / "libero_p" / name / f"{name}_ep{int(i):03d}_*.mp4"))
    else:
        sd, rest = eid.split("_", 1)
        task, seed = rest.rsplit("_s", 1)
        v = glob.glob(str(relabel / sd / "*" / f"{task}_seed{seed}" / "**" / "*.mp4"), recursive=True)
    return sorted(v)[0] if v else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--relabel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    rep = json.load(open(a.report))
    groups = defaultdict(list)
    for e in rep["episodes"]:
        lab = e["label_b1"] + (f"__{e['sub']}" if e["label_b1"] == "unlabelled" and e.get("sub") else "")
        groups[(e["setting"], lab)].append(e)
    made, missing = 0, []
    for (setting, lab), eps in sorted(groups.items()):
        d = Path(a.out) / setting / lab
        d.mkdir(parents=True, exist_ok=True)
        k = 0
        for e in sorted(eps, key=lambda x: x["episode"]):
            if k >= a.n:
                break
            v = video_for(setting, e["episode"], Path(a.root), Path(a.relabel))
            if v is None:
                missing.append(e["episode"])
                continue
            shutil.copy(v, d / f"{e['episode']}.mp4")
            (d / f"{e['episode']}.json").write_text(json.dumps(e, indent=1))
            k += 1
            made += 1
        print(f"{setting:16s} {lab:40s} {len(eps):3d} episodes, {k} clips")
    print("clips", made, "no video for", missing)


if __name__ == "__main__":
    main()
