"""LIBERO hdf5 demos -> DEM training samples, mirroring `policy.data.RoboCasaDataset`.

One sample is one frame t of one demo:
  images  uint8 [2, 256, 256, 3]   agentview, wrist; flipped upright, resized from 128 (bilinear)
  state   float32 [8]              stage-1 normalized (per-task quantiles to [-1, 1]); layout in policy/libero/sim.py
  actions float32 [16, 7]          actions t .. t+15, stage-1 normalized; past the end the last action repeats
  mask    bool [16]                False where padded (not used by the loss, as for RoboCasa)
  text    str                      the task's language instruction
  task    int                      index into `tasks`

"Task" here is `<suite>/<task_name>` (for example `libero_spatial/pick_up_the_black_bowl_..._plate`),
so norm_stats keys never collide across suites. Normalization reuses `policy.data` (stage 1 here,
stage 2 z-score on the policy's normalizers).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from policy.data import CHUNK, norm_stats_from_arrays, task_quantiles
from policy.libero import sim


def suite_tasks(suite: str, root: Path | None = None) -> list[str]:
    """All `<suite>/<task_name>` keys with a demo file, in file-name order (no LIBERO import needed)."""
    d = Path(root or sim.data_root()) / suite
    return [f"{suite}/{p.name[:-len('_demo.hdf5')]}" for p in sorted(d.glob("*_demo.hdf5"))]


def demo_path(task: str, root: Path | None = None) -> Path:
    return Path(root or sim.data_root()) / f"{task}_demo.hdf5"


def task_language(path: Path) -> str:
    """Instruction from the hdf5's problem_info (falls back to the file name)."""
    import json
    import h5py
    with h5py.File(path, "r") as f:
        pi = f["data"].attrs.get("problem_info")
        if pi is not None:
            lang = json.loads(pi).get("language_instruction", "")
            if lang:
                return " ".join(lang.split()) if isinstance(lang, str) else " ".join(lang)
    name = path.name[:-len("_demo.hdf5")]
    words = [w for w in name.split("_") if not (w.isupper() or w.startswith("SCENE"))]
    return " ".join(words)


def load_task_table(task: str, root: Path | None = None, extra_root: Path | None = None) -> dict:
    """One task's demos. With extra_root (generated demos, policy/libero/gen_demos.py), the task's file there, if
    any, is appended after the human demos: episodes n_human.. are generated, read from paths[1]."""
    p = demo_path(task, root)
    low = sim.demo_lowdim(p)
    n_human, paths = len(low["action"]), [p]
    xp = demo_path(task, extra_root) if extra_root else None
    if xp is not None and xp.exists():
        x = sim.demo_lowdim(xp)
        for k in ("keys", "state", "action"):
            low[k] = low[k] + x[k]
        paths.append(xp)
    lens = np.asarray([len(a) for a in low["action"]])
    starts = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    tb = {"task": task, "path": p, "keys": low["keys"], "lens": lens, "starts": starts,
          "states": np.concatenate(low["state"]), "actions": np.concatenate(low["action"]),
          "instr": [task_language(p)] * len(lens)}
    if extra_root:
        tb.update(paths=paths, n_human=n_human)
    return tb


class LiberoDataset:
    """Map-style dataset over (task, demo, frame). Works as a torch Dataset; hdf5 files open lazily per worker."""

    def __init__(self, tasks: list[str], cams: tuple[str, ...] = sim.DEFAULT_CAMS, chunk: int = CHUNK,
                 norm_stats: dict | None = None, episodes: dict | None = None, root: Path | None = None,
                 size: int = 256, fmt: str = "sentence", labels_dir: str | None = None, mark_radius: int = 4,
                 prims_dir: str | None = None, primitives: bool = False, holdout: int = 0,
                 point_noise_cm: float = 2.0, spline: bool = False, spline_out: str | None = None,
                 extra_root: str | None = None, extra_prims_dir: str | None = None):
        self.tasks, self.cams, self.chunk, self.size = list(tasks), list(cams), chunk, size
        if fmt not in ("sentence", "points_2d", "points_3d_dist", "sentence_pm"):
            raise ValueError(f"LIBERO supports the sentence, points_2d, points_3d_dist and sentence_pm formats, not {fmt!r}")
        # generated demos (--extra-data): appended per task after the human ones; holdout never applies to them
        self.extra_root, self.extra_prims_dir = extra_root, extra_prims_dir
        if extra_root and fmt == "points_2d":
            raise ValueError("--extra-data does not support points_2d (no labels for generated demos)")
        if extra_root and fmt in ("points_3d_dist", "sentence_pm") and not extra_prims_dir:
            raise ValueError(f"{fmt} with --extra-data needs --extra-prims-dir (policy.libero.prims on the generated files)")
        self.tables = [load_task_table(t, root, Path(extra_root) if extra_root else None) for t in self.tasks]
        self.fmt, self.mark_radius = fmt, mark_radius
        self.labels = None
        if fmt == "points_2d":      # kv_text + marks on agentview (policy/libero/points.py)
            from policy.libero.points import load_labels
            self.labels = load_labels(self.tasks, labels_dir)
        # points_3d_dist (RoboCasa's 3D recipe): each camera image is replaced by distance-to-grasp, distance-to-
        # place and height channels computed from the demo's re-rendered point map (policy/libero/prims.py).
        # Whole-task command (arm A): kv_text + grasp/place points; primitives (arm P): "primitive: <name>" + the
        # segment's target/goal, samples only inside the segment (plus PRE_OVERLAP frames before its start).
        self.prims_dir, self.primitives, self.plabels = prims_dir, primitives, None
        self.point_noise = point_noise_cm / 100.0      # Gaussian noise on the command points (RoboCasa default 2 cm)
        if primitives and fmt != "points_3d_dist":
            raise ValueError("LIBERO primitives use the points_3d_dist format")
        # sentence_pm (the matched sentence arm for arm A): each camera image is the xyz point map of the same
        # re-rendered demo (RoboCasa's sentence_pm), the command is the task's sentence; same demos as arm A.
        if fmt in ("points_3d_dist", "sentence_pm"):
            from policy.libero import prims as P
            if not prims_dir:
                raise ValueError(f"{fmt} needs --prims-dir (policy.libero.prims trace + segment)")
            self.plabels = [P.load_labels(prims_dir, t) for t in self.tasks]
            seg_eps = {t: sorted(d["episodes"]) for t, d in zip(self.tasks, self.plabels)}
            if holdout:     # the last `holdout` demos of each task stay out (primitive scoring from demo states)
                seg_eps = {t: [e for e in v if e < 50 - holdout] for t, v in seg_eps.items()}
            if extra_root:  # generated demos' labels, episode ids shifted by n_human; added after the holdout cut
                for ti, tb in enumerate(self.tables):
                    if len(tb["paths"]) < 2:
                        continue
                    t, off = self.tasks[ti], tb["n_human"]
                    xl = P.load_labels(extra_prims_dir, t)      # missing labels file: error, never a silent drop
                    self.plabels[ti] = {**self.plabels[ti], "episodes": {**self.plabels[ti]["episodes"],
                                        **{off + e: v for e, v in xl["episodes"].items() if off + e < len(tb["lens"])}}}
                    seg_eps[t] = seg_eps[t] + sorted(off + e for e in xl["episodes"] if off + e < len(tb["lens"]))
            episodes = {t: [e for e in v if episodes is None or e in (episodes.get(t) or v)] for t, v in seg_eps.items()}

        def kept(tb):
            keep = episodes.get(tb["task"]) if episodes else None
            if keep is None:
                return tb["states"], tb["actions"]
            rows = np.concatenate([np.arange(tb["starts"][e], tb["starts"][e] + tb["lens"][e]) for e in keep])
            return tb["states"][rows], tb["actions"][rows]
        self.norm_stats = norm_stats or norm_stats_from_arrays({t["task"]: kept(t) for t in self.tables})
        self.quant = [task_quantiles(self.norm_stats, t) for t in self.tasks]
        idx = []
        for ti, tb in enumerate(self.tables):
            keep = episodes.get(tb["task"]) if episodes else None
            for ep, n in enumerate(tb["lens"]):
                if keep is not None and ep not in keep:
                    continue
                g0 = tb["starts"][ep]
                if self.primitives:     # one row per (frame, segment): [ti, ep, t, g, seg]
                    from policy.libero.prims import PRE_OVERLAP
                    for si, sg in enumerate(self.plabels[ti]["episodes"][ep]["segments"]):
                        ts = np.arange(max(0, sg["start"] - (PRE_OVERLAP if si else 0)), sg["end"])
                        idx.append(np.stack([np.full(len(ts), ti), np.full(len(ts), ep), ts, g0 + ts,
                                             np.full(len(ts), si)], 1))
                else:
                    idx.append(np.stack([np.full(n, ti), np.full(n, ep), np.arange(n), g0 + np.arange(n),
                                         np.full(n, -1)], 1))
        self.index = np.concatenate(idx).astype(np.int64)
        self._fh: dict = {}
        # B-spline pilot (policy/libero/spline_glue.py): the target is the remaining segment's K x 13 spline tokens,
        # standardized with stats from a fixed stride of the training samples, saved next to the checkpoint
        self.spline = None
        if spline:
            if not primitives:
                raise ValueError("--libero-spline needs --libero-primitives")
            from policy.libero import spline_glue as SG
            sub = self.index[:: max(1, len(self.index) // 4000)]
            self.spline = SG.TokenStats.from_tokens(np.stack([self._tokens(*(int(v) for v in r)) for r in sub]))
            if spline_out:
                self.spline.save(spline_out)

    def _tokens(self, ti: int, ep: int, t: int, g: int, si: int) -> np.ndarray:
        from policy.libero import spline_glue as SG
        tb = self.tables[ti]
        end = self.plabels[ti]["episodes"][ep]["segments"][si]["end"]
        s0 = int(tb["starts"][ep])
        return SG.fit(tb["actions"][s0 + t: s0 + max(end, t + 1)])

    def __len__(self) -> int:
        return len(self.index)

    def instructions(self) -> list[str]:
        if self.primitives:
            from policy.libero.prims import prim_text
            return sorted({prim_text(sg["name"]) for d in self.plabels for v in d["episodes"].values()
                           for sg in v["segments"]})
        if self.plabels is not None and self.fmt != "sentence_pm":
            return sorted({d["text"] for d in self.plabels})
        if self.labels is not None:
            return sorted({c["kv_text"] for d in self.labels.values() for c in d.values()})
        return sorted({s for tb in self.tables for s in tb["instr"]})

    def _gen(self, ti: int, ep: int) -> bool:
        """True for a generated demo (--extra-data)."""
        return "n_human" in self.tables[ti] and ep >= self.tables[ti]["n_human"]

    def demo_counts(self) -> dict:
        """{suite: [human demos, generated demos]} that the training index actually uses."""
        out: dict = {}
        for ti, ep in {(int(r[0]), int(r[1])) for r in self.index}:
            c = out.setdefault(self.tasks[ti].split("/")[0], [0, 0])
            c[int(self._gen(ti, ep))] += 1
        return dict(sorted(out.items()))

    def _file(self, ti: int, ep: int = 0):
        key = ("gen", ti) if self._gen(ti, ep) else ti
        f = self._fh.get(key)
        if f is None:
            import h5py
            f = self._fh[key] = h5py.File(self.tables[ti]["paths"][1] if key != ti else self.tables[ti]["path"], "r")
        return f

    def _images(self, ti: int, ep: int, t: int) -> np.ndarray:
        d = self._file(ti, ep)["data"][self.tables[ti]["keys"][ep]]["obs"]
        return np.stack([sim.upright(d[sim.CAMERAS[c][1]][t], self.size) for c in self.cams])

    def _pm(self, ti: int, ep: int) -> np.ndarray:
        key = ("pm", ti, ep)
        a = self._fh.get(key)
        if a is None:
            from policy.libero.prims import pm_file
            if self._gen(ti, ep):
                fn = pm_file(self.extra_prims_dir, self.tasks[ti], ep - self.tables[ti]["n_human"])
            else:
                fn = pm_file(self.prims_dir, self.tasks[ti], ep)
            a = self._fh[key] = np.load(fn, mmap_mode="r")
        return a

    def _dist_images(self, ti: int, ep: int, t: int, grasp, place) -> np.ndarray:
        import cv2
        from policy.variants import distmap_to_image
        pm = self._pm(ti, ep)[t].astype(np.float32)          # [K, 3, 128, 128]
        out = []
        for k in range(len(self.cams)):
            im = distmap_to_image(pm[k], grasp, place)
            out.append(cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_NEAREST))
        return np.stack(out)

    def _pm_images(self, ti: int, ep: int, t: int) -> np.ndarray:
        import cv2
        from policy.variants import pointmap_to_image
        pm = self._pm(ti, ep)[t].astype(np.float32)          # [K, 3, 128, 128]
        return np.stack([cv2.resize(pointmap_to_image(pm[k]), (self.size, self.size), interpolation=cv2.INTER_NEAREST)
                         for k in range(len(self.cams))])

    def __getitem__(self, i: int) -> dict:
        ti, ep, t, g, si = (int(v) for v in self.index[i])
        tb = self.tables[ti]
        n = int(tb["lens"][ep])
        end = n
        if si >= 0:     # primitive: the action chunk stops at the segment end (last action repeated after it)
            end = self.plabels[ti]["episodes"][ep]["segments"][si]["end"]
        steps = np.arange(t, t + self.chunk)
        mask = steps < end
        rows = int(tb["starts"][ep]) + np.minimum(steps, end - 1)
        qs, qa = self.quant[ti]
        if self.fmt == "sentence_pm":
            images, text = self._pm_images(ti, ep, t), tb["instr"][ep]
        elif self.plabels is not None:
            lab = self.plabels[ti]["episodes"][ep]
            if si >= 0:
                from policy.libero.prims import prim_text
                sg = lab["segments"][si]
                text, gp, pp = prim_text(sg["name"]), sg["target"], sg["goal"]
            else:
                text, gp, pp = self.plabels[ti]["text"], lab["grasp"], lab["place"]
            nz = lambda p: None if p is None else (np.asarray(p) + np.random.randn(3) * self.point_noise)  # noqa: E731
            images = self._dist_images(ti, ep, t, nz(gp), nz(pp))
        else:
            images, text = self._images(ti, ep, t), tb["instr"][ep]
        if self.labels is not None:
            from policy.libero.points import CAM, mark
            cmd = self.labels[self.tasks[ti]][ep]
            text = cmd["kv_text"]
            images = np.stack([mark(im, cmd, self.mark_radius) if c == CAM else im
                               for c, im in zip(self.cams, images)])
        if self.spline is not None:
            from policy.libero.spline_glue import N_CTRL
            acts, mask = self.spline.normalize(self._tokens(ti, ep, t, g, si)), np.ones(N_CTRL, bool)
        else:
            acts = qa.normalize(tb["actions"][rows]).astype(np.float32)
        return {"images": images,
                "state": qs.normalize(tb["states"][g]).astype(np.float32),
                "actions": acts,
                "mask": mask, "text": text, "task": ti, "episode": ep, "frame": t,
                "progress": np.float32(t / max(1, n - 1))}

    def raw(self, i: int) -> dict:
        ti, ep, t, g, _ = (int(v) for v in self.index[i])
        tb = self.tables[ti]
        n = int(tb["lens"][ep])
        rows = tb["starts"][ep] + np.minimum(np.arange(t, t + self.chunk), n - 1)
        return {"state": tb["states"][g], "actions": tb["actions"][rows]}

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_fh"] = {}
        return d
