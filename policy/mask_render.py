"""Training masks for masked fine-tuning (test 3): per demo frame, which pixels show the robot, the target object
or the target fixture. Simulator segmentation on TRAINING kitchens only (allowed for training; docs/research_journal.md, test 3).

For each demo: reset to its scene, set states[t], render MuJoCo geom segmentation from the dataset cameras and
keep robot | target (policy/masking.geom_tables). One file per episode:

    <out>/<task>/episode_NNNNNN.npz   bits_<cam> uint8 [T, H, W/8] (np.packbits along W, top-row-first),
                                      cams, n_frames, keep_frac_<cam> [T]

    python -m policy.mask_render --task OpenDrawer --chunk 0 --chunk-size 25 --cams left wrist --out $SCR/masks
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from policy import paths, sim


def episode_file(base: Path, task: str, ep: int) -> Path:
    return Path(base) / task / f"episode_{ep:06d}.npz"


def render_masks(env, ds: Path, task: str, ep: int, cams: list[str], size: int = 256, snap: Path | None = None):
    from policy.masking import geom_tables, seg_ids
    states, _, _ = sim.episode_extras(ds, ep)
    T = len(states)
    sim.reset_to_episode(env, ds, ep)
    tab = geom_tables(env, task)
    keep_tab = tab["robot"] | tab["target"]
    out = {"cams": np.array(cams), "n_frames": np.int64(T)}
    s = env.sim
    bits = {c: np.zeros((T, size, size // 8), np.uint8) for c in cams}
    frac = {c: np.zeros(T, np.float32) for c in cams}
    tfrac = {c: np.zeros(T, np.float32) for c in cams}
    for t in range(T):
        s.set_state_from_flattened(states[t])
        s.forward()
        for c in cams:
            ids = seg_ids(env, c, size)
            valid = ids >= 0
            idc = np.where(valid, ids, 0)
            k = valid & keep_tab[idc]
            bits[c][t] = np.packbits(k, axis=-1)
            frac[c][t] = k.mean()
            tfrac[c][t] = (valid & tab["target"][idc]).mean()
    for c in cams:
        out[f"bits_{c}"], out[f"keep_frac_{c}"], out[f"target_frac_{c}"] = bits[c], frac[c], tfrac[c]
    if snap is not None:                      # check by eye: dataset frame, masked, at t = 0 and T/2
        import imageio
        from policy.extract_frames import decode_video, video_path
        from policy.masking import apply_fill, dilate
        rows = []
        for c in cams:
            vid = decode_video(video_path(ds, c, ep))
            row = []
            for t in (0, T // 2):
                m = dilate(np.unpackbits(bits[c][t], axis=-1).astype(bool), 2)
                row += [vid[t], apply_fill(vid[t], m)]
            rows.append(np.concatenate(row, 1))
        snap.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(snap, np.concatenate(rows, 0))
    return out


class MaskStore:
    """Reader: keep-mask (bool [H, W]) for (task, episode, frame, cam), or None if not rendered."""

    def __init__(self, base: Path, max_open: int = 256):
        self.base, self.max_open, self._eps, self._has = Path(base), max_open, {}, {}

    def has(self, task: str, ep: int) -> bool:
        k = (task, ep)
        if k not in self._has:
            self._has[k] = episode_file(self.base, task, ep).exists()
        return self._has[k]

    def mask(self, task: str, ep: int, t: int, cam: str):
        key = (task, ep)
        z = self._eps.get(key)
        if z is None:
            f = episode_file(self.base, task, ep)
            if not f.exists():
                return None
            if len(self._eps) >= self.max_open:
                self._eps.pop(next(iter(self._eps)))
            z = self._eps[key] = {k: v for k, v in np.load(f).items() if k.startswith("bits_")}
        b = z.get(f"bits_{cam}")
        if b is None:
            return None
        return np.unpackbits(b[min(t, len(b) - 1)], axis=-1).astype(bool)

    def __getstate__(self):                   # DataLoader workers: no open files carried over
        return {"base": self.base, "max_open": self.max_open, "_eps": {}, "_has": {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=25)
    ap.add_argument("--max-episode", type=int, default=100, help="only demos 0..N-1")
    ap.add_argument("--cams", nargs="+", default=["left", "wrist"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = paths.task_dir(a.task)
    eps = [e for e in range(a.chunk * a.chunk_size, (a.chunk + 1) * a.chunk_size) if e < a.max_episode]
    from policy.extract_frames import episode_lengths
    eps = [e for e in eps if e < len(episode_lengths(ds)) and not episode_file(Path(a.out), a.task, e).exists()]
    print(f"{a.task} chunk {a.chunk}: {len(eps)} to render", flush=True)
    if not eps:
        return
    env = sim.make_env(ds, cams=a.cams, size=256)
    for ep in eps:
        t0 = time.time()
        try:
            snap = Path(a.out) / "snaps" / f"{a.task}_ep{ep:06d}.png" if ep % a.chunk_size == 0 else None
            arr = render_masks(env, ds, a.task, ep, a.cams, snap=snap)
        except Exception as e:
            print(f"{a.task} ep {ep}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        f = episode_file(Path(a.out), a.task, ep)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp.npz")
        np.savez_compressed(tmp, **arr)
        tmp.rename(f)
        print(json.dumps({"task": a.task, "episode": ep, "frames": int(arr["n_frames"]),
                          "seconds": round(time.time() - t0, 1),
                          **{f"keep_{c}": round(float(arr[f"keep_frac_{c}"].mean()), 3) for c in a.cams},
                          **{f"target_{c}": round(float(arr[f"target_frac_{c}"].mean()), 3) for c in a.cams}}),
              flush=True)
    env.close()


if __name__ == "__main__":
    main()
