"""RoboCasa LeRobot demos -> DEM training samples.

One sample is one frame t of one demo:
  images  uint8 [K, 256, 256, 3]   cameras in `cams` order (default left, right agent view)
  state   float32 [16]             stage-1 normalized (per-task quantiles to [-1, 1])
  actions float32 [16, 12]         actions t .. t+15, stage-1 normalized; past the episode end
                                   the last action is repeated
  mask    bool [16]                False where the chunk was padded. The loss does NOT use it (DEM.loss has
                                   no mask): padded steps train on the repeated last action, a deliberate
                                   choice that teaches the policy to hold still at the end
  text    str                      the episode's instruction
  task    int                      index into `tasks`

Normalization follows the DEM research code (`DEM.load_research_checkpoints`):
stage 1 maps each task's q01..q99 to [-1, 1] (constant dims map to -1 and are
restored exactly), stage 2 z-scores with statistics over all training tasks.
The dataset applies stage 1; the policy's own normalizers hold stage 2.
Both are saved in `norm_stats.json`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy import paths
from policy.extract_frames import FrameStore, decode_video, episode_lengths, video_path

CHUNK = 16


# ---------------------------------------------------------------- normalization
@dataclass
class Quantile:
    """numpy twin of `dem.Normalizer.from_quantiles`."""
    lo: np.ndarray
    hi: np.ndarray
    eps: float = 1e-6

    def __post_init__(self):
        self.lo = np.asarray(self.lo, np.float64)
        self.hi = np.asarray(self.hi, np.float64)
        self.valid = (self.hi - self.lo) > self.eps
        rng = np.where(self.valid, self.hi - self.lo, 1.0)
        self.offset, self.scale = self.lo + rng / 2, rng / 2

    def normalize(self, x):
        return (np.asarray(x, np.float64) - self.offset) / self.scale

    def unnormalize(self, y):
        x = np.asarray(y, np.float64) * self.scale + self.offset
        return np.where(self.valid, x, self.lo)


def shipped_quantiles(task: str) -> tuple[tuple, tuple]:
    """q01/q99 for state and action from the dataset's own meta/stats.json (as the DEM research code used)."""
    with open(paths.task_dir(paths.source_task(task)) / "meta" / "stats.json") as f:   # __pre: target's
        st = json.load(f)
    return ((np.asarray(st["observation.state"]["q01"]), np.asarray(st["observation.state"]["q99"])),
            (np.asarray(st["action"]["q01"]), np.asarray(st["action"]["q99"])))


def norm_stats_from_arrays(per_task: dict[str, tuple[np.ndarray, np.ndarray]], clip: float = 0.0,
                           quantiles: str = "recompute") -> dict:
    """per_task: task -> (states [N, 16], actions [N, 12]) over every frame. `clip` clips stage-1 values.
    `quantiles`: "recompute" (over the given frames) or "dataset" (the shipped meta/stats.json; the z-score
    stage is still computed here, since the research norm.pt is not public)."""
    out = {"per_task": {}, "zscore": {}, "clip": clip, "quantiles": quantiles}
    s1_s, s1_a = [], []
    for task, (s, a) in per_task.items():
        if quantiles == "dataset":
            qs, qa = shipped_quantiles(task)
        else:
            qs = (np.quantile(s, 0.01, 0), np.quantile(s, 0.99, 0))
            qa = (np.quantile(a, 0.01, 0), np.quantile(a, 0.99, 0))
        out["per_task"][task] = {"state": {"q01": qs[0].tolist(), "q99": qs[1].tolist()},
                                 "action": {"q01": qa[0].tolist(), "q99": qa[1].tolist()}}
        ns, na = Quantile(*qs).normalize(s), Quantile(*qa).normalize(a)
        if clip:
            ns, na = np.clip(ns, -clip, clip), np.clip(na, -clip, clip)
        s1_s.append(ns)
        s1_a.append(na)
    S, A = np.concatenate(s1_s), np.concatenate(s1_a)
    out["zscore"] = {"state": {"mean": S.mean(0).tolist(), "std": S.std(0).tolist()},
                     "action": {"mean": A.mean(0).tolist(), "std": A.std(0).tolist()}}
    return out


def task_quantiles(stats: dict, task: str) -> tuple[Quantile, Quantile]:
    t = stats["per_task"][task]
    return Quantile(t["state"]["q01"], t["state"]["q99"]), Quantile(t["action"]["q01"], t["action"]["q99"])


def segment_quantiles(s: np.ndarray, a: np.ndarray, eps: float = 1e-6, sparse: float = 0.1) -> dict:
    """Stage-1 q01/q99 over composite-segment frames. A dim whose q01..q99 range is under `sparse` x its min..max
    range gets min/max instead. That covers dims that are zero in most frames and move in a few (base motion in a
    pick-place subtask): q01 == q99 would leave them dead (they unnormalize to a constant), and a tiny nonzero
    range sends the rare moves to stage-1 values of 100+ (PickPlaceCounterToStove base x: 155 with q01/q99,
    smoke job 35082190), which then dominate the MSE."""
    out = {}
    for key, x in (("state", s), ("action", a)):
        lo, hi = np.quantile(x, 0.01, 0), np.quantile(x, 0.99, 0)
        mn, mx = x.min(0), x.max(0)
        fix = ((mx - mn) > eps) & ((hi - lo) < sparse * (mx - mn))
        lo, hi = np.where(fix, mn, lo), np.where(fix, mx, hi)
        out[key] = {"q01": lo.tolist(), "q99": hi.tolist()}
    return out


def subtask_stats_from_tables(tables: list[dict]) -> dict:
    """Per-subtask-type stage-1 statistics from composite segment tables (`load_composite_table`, which already
    leaves out the held-out evaluation episodes). Returns {"per_subtask": {subtask name: q}, "per_skill":
    {atomic task: q pooled over every segment that maps to it (atomic_for)}}. `per_subtask` normalizes training
    segments and the scripted composite evaluation (keyed by the demo's subtask name); `per_skill` serves the
    agent paths, where the agent names one of the 18 atomic skills and that name is not a composite subtask name."""
    by_name, by_skill = {}, {}
    for tb in tables:
        if not tb.get("composite"):
            continue
        for k in range(len(tb["lens"])):
            rows = np.arange(tb["starts"][k], tb["starts"][k] + tb["lens"][k])
            by_name.setdefault(tb["seg_name"][k], []).append((tb, rows))
            by_skill.setdefault(tb["seg_task"][k], []).append((tb, rows))

    def q(parts):
        return segment_quantiles(np.concatenate([tb["states"][r] for tb, r in parts]),
                                 np.concatenate([tb["actions"][r] for tb, r in parts]))
    return {"per_subtask": {n: q(p) for n, p in sorted(by_name.items())},
            "per_skill": {n: q(p) for n, p in sorted(by_skill.items())}}


def find_subtask_stats(stats: dict, subtask: str | None = None, skill: str | None = None):
    """Per-subtask stage-1 quantiles if the stats hold them: `subtask` (a demo subtask name) looks in per_subtask;
    `skill` (an atomic skill name chosen by an agent) looks in per_subtask, then per_skill. Returns
    (label, (state Quantile, action Quantile)) or None if absent (callers then fall back to the atomic task's
    statistics, as every checkpoint before Nov 29 does)."""
    seg = stats.get("segment_stats") or {}
    for table, key in (("per_subtask", subtask), ("per_subtask", skill), ("per_skill", skill)):
        t = (seg.get(table) or {}).get(key) if key else None
        if t:
            return (f"{table}:{key}",
                    (Quantile(t["state"]["q01"], t["state"]["q99"]), Quantile(t["action"]["q01"], t["action"]["q99"])))
    return None


def subtask_quantiles(stats: dict, subtask: str | None = None, skill: str | None = None):
    hit = find_subtask_stats(stats, subtask, skill)
    return hit[1] if hit else None


def zscore_normalizers(stats: dict):
    """Stage-2 normalizers to put on the policy (`policy.action_norm`, `policy.proprio_norm`)."""
    from dem import Normalizer
    z = stats["zscore"]
    return (Normalizer.from_mean_std(np.asarray(z["action"]["mean"]), np.asarray(z["action"]["std"])),
            Normalizer.from_mean_std(np.asarray(z["state"]["mean"]), np.asarray(z["state"]["std"])))


# ---------------------------------------------------------------- episodes
def load_task_table(task: str) -> dict:
    """All per-frame low-dim data of a task, concatenated in episode order."""
    import pandas as pd
    ds = paths.task_dir(task)
    lens = episode_lengths(ds)
    if paths.is_mg_task(task):          # MimicGen: only the first mg_episodes() demos (frames extracted for those)
        lens = lens[: paths.mg_episodes(task)]
    with open(ds / "meta" / "tasks.jsonl") as f:
        texts = {d["task_index"]: d["task"] for d in map(json.loads, filter(str.strip, f))}
    states, actions, instr = [], [], []
    for ep, n in enumerate(lens):
        f = next(ds.glob(f"data/*/episode_{ep:06d}.parquet"))
        df = pd.read_parquet(f, columns=["observation.state", "action", "annotation.human.task_description"])
        assert len(df) == n, f"{task} ep {ep}: parquet has {len(df)} rows, episodes.jsonl says {n}"
        states.append(np.stack(df["observation.state"].to_list()))
        actions.append(np.stack(df["action"].to_list()))
        instr.append(texts[int(df["annotation.human.task_description"].iloc[0])])
    starts = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return {"task": task, "dir": ds, "lens": np.asarray(lens), "starts": starts,
            "states": np.concatenate(states), "actions": np.concatenate(actions), "instr": instr}


def label_runs(lang: np.ndarray, name: np.ndarray, strings: dict) -> list[dict]:
    """Per-frame subtask label ids -> runs [{lang, name, start, len}] (composite demos' annotation.human.subtask)."""
    segs, start, n = [], 0, len(lang)
    for t in range(1, n + 1):
        if t == n or lang[t] != lang[start]:
            segs.append({"lang": strings.get(int(lang[start]), ""), "name": strings.get(int(name[start]), ""),
                         "start": start, "len": t - start})
            start = t
    return segs


def keep_segment(sg: dict, min_len: int = 4) -> bool:
    """Training segments: drop the closing "task complete" label (not a command, composite.py skips it too),
    unlabeled runs and runs shorter than `min_len` frames."""
    return bool(sg["lang"]) and "task complete" not in sg["lang"].lower() and sg["len"] >= min_len


def load_composite_table(task: str, skip_episodes=range(20), min_len: int = 4) -> dict:
    """A composite task as subtask segments. Same layout as `load_task_table`, except that its "episodes" are
    subtask segments: `lens`/`starts` index segments inside the full per-frame arrays (so global frame indices
    still match the task's frame store), `instr` is each segment's subtask instruction and `seg_task` the
    atomic task whose stage-1 statistics normalize it (policy.composite.atomic_for, the same mapping the
    composite evaluation uses). Episodes in `skip_episodes` (default 0-19, the composite evaluation scenes)
    give no segments."""
    import pandas as pd
    from policy.composite import atomic_for
    ds = paths.task_dir(task)
    lens = episode_lengths(ds)
    with open(ds / "meta" / "tasks.jsonl") as f:
        strings = {d["task_index"]: d["task"] for d in map(json.loads, filter(str.strip, f))}
    skip = set(int(e) for e in skip_episodes)
    states, actions, s_len, s_start, instr, seg_task, seg_ep, names = [], [], [], [], [], [], [], []
    g = 0
    cols = ["observation.state", "action", "annotation.human.subtask", "annotation.human.subtask_name"]
    for ep, n in enumerate(lens):
        df = pd.read_parquet(next(ds.glob(f"data/*/episode_{ep:06d}.parquet")), columns=cols)
        assert len(df) == n, f"{task} ep {ep}: parquet has {len(df)} rows, episodes.jsonl says {n}"
        states.append(np.stack(df["observation.state"].to_list()))
        actions.append(np.stack(df["action"].to_list()))
        if ep not in skip:
            for sg in label_runs(df[cols[2]].to_numpy(), df[cols[3]].to_numpy(), strings):
                if keep_segment(sg, min_len):
                    s_start.append(g + sg["start"]); s_len.append(sg["len"]); instr.append(sg["lang"])
                    seg_task.append(atomic_for(sg["name"], sg["lang"])); seg_ep.append(ep); names.append(sg["name"])
        g += n
    return {"task": task, "dir": ds, "composite": True, "lens": np.asarray(s_len, np.int64),
            "starts": np.asarray(s_start, np.int64), "states": np.concatenate(states),
            "actions": np.concatenate(actions), "instr": instr, "seg_task": seg_task, "seg_episode": seg_ep,
            "seg_name": names}


class RoboCasaDataset:
    """Map-style dataset over (task, episode, frame). Works as a torch Dataset.

    Composite tasks (`composite`) add one table per task whose "episodes" are subtask segments
    (`load_composite_table`); they are normalized with their mapped atomic task's statistics and never
    enter the statistics themselves."""

    def __init__(self, tasks: list[str], cams: tuple[str, ...] = ("left", "right"), chunk: int = CHUNK,
                 norm_stats: dict | None = None, frames_base: Path | None = None, episodes: dict | None = None,
                 use_video: bool = False, clip: float = 0.0, quantiles: str = "recompute",
                 composite: list[str] | None = None, composite_holdout: int = 20, segment_stats: bool = False):
        """`episodes`: optional task -> list of episode ids to keep (for held-out splits).
        `composite`: composite task names; their episodes 0..composite_holdout-1 are left out.
        `segment_stats`: normalize composite segments with per-subtask-type stage-1 statistics computed from the
        composite segments themselves (norm_stats["segment_stats"], added here unless the given stats already
        hold them, e.g. on resume) instead of their mapped atomic task's. Stage 2 (z-score) is unchanged."""
        self.tasks, self.cams, self.chunk = list(tasks), list(cams), chunk
        self.tables = [load_task_table(t) for t in self.tasks]
        self.n_atomic = len(self.tables)
        for t in composite or []:
            self.tables.append(load_composite_table(t, skip_episodes=range(composite_holdout)))
            self.tasks.append(t)
        def kept(tb):   # statistics only over the episodes this dataset trains on (held-out splits)
            keep = episodes.get(tb["task"]) if episodes else None
            if keep is None:
                return tb["states"], tb["actions"]
            rows = np.concatenate([np.arange(tb["starts"][e], tb["starts"][e] + tb["lens"][e]) for e in keep])
            return tb["states"][rows], tb["actions"][rows]
        self.clip = clip if not norm_stats else norm_stats.get("clip", 0.0)
        self.norm_stats = norm_stats or norm_stats_from_arrays(
            {t["task"]: kept(t) for t in self.tables if not t.get("composite")}, clip, quantiles)
        self.quant = [None if tb.get("composite") else task_quantiles(self.norm_stats, tb["task"])
                      for tb in self.tables]
        self.segment_stats = bool(segment_stats)
        comp = [tb for tb in self.tables if tb.get("composite")]
        if self.segment_stats and comp and not (self.norm_stats.get("segment_stats") or {}).get("per_subtask"):
            self.norm_stats["segment_stats"] = dict(subtask_stats_from_tables(comp), holdout=composite_holdout,
                                                    source="composite segments of " + " ".join(t["task"] for t in comp))
        self._seg_quant: dict = {}
        self._name_quant: dict = {}
        for tb in self.tables:
            if self.segment_stats:
                for nm in set(tb.get("seg_name", [])):
                    q = subtask_quantiles(self.norm_stats, subtask=nm)
                    if q is None:
                        raise ValueError(f"composite {tb['task']}: no segment statistics for subtask {nm}")
                    self._name_quant[nm] = q
                continue
            for at in set(tb.get("seg_task", [])):
                if at not in self.norm_stats["per_task"]:
                    raise ValueError(f"composite {tb['task']}: no statistics for mapped atomic task {at}")
                self._seg_quant[at] = task_quantiles(self.norm_stats, at)
        self.frames_base, self.use_video = frames_base, use_video
        self._stores: dict = {}
        idx = []
        for ti, tb in enumerate(self.tables):
            keep = episodes.get(tb["task"]) if episodes and not tb.get("composite") else None
            for ep, n in enumerate(tb["lens"]):
                if keep is not None and ep not in keep:
                    continue
                g0 = tb["starts"][ep]
                idx.append(np.stack([np.full(n, ti), np.full(n, ep), np.arange(n), g0 + np.arange(n)], 1))
        self.index = np.concatenate(idx).astype(np.int64)    # rows: task, episode, frame, global frame

    def __len__(self) -> int:
        return len(self.index)

    def sample_weights(self, composite_frac: float) -> np.ndarray:
        """Per-sample weights so that a fraction `composite_frac` of draws are composite-segment frames
        (uniform within atomic frames and within composite frames)."""
        comp = self.index[:, 0] >= self.n_atomic
        nc, na = int(comp.sum()), int((~comp).sum())
        if nc == 0 or na == 0:
            return np.ones(len(self.index))
        return np.where(comp, composite_frac / nc, (1 - composite_frac) / na)

    def self_weights(self, self_frac: float) -> np.ndarray:
        """Per-sample weights so that a fraction `self_frac` of draws are frames of self-collected tasks
        (<Task>__self_<tag>, paths.is_self_task), uniform within self frames and within the other frames."""
        is_self = np.array([paths.is_self_task(tb["task"]) for tb in self.tables])
        sel = is_self[self.index[:, 0]]
        ns, no = int(sel.sum()), int((~sel).sum())
        if ns == 0 or no == 0:
            return np.ones(len(self.index))
        return np.where(sel, self_frac / ns, (1 - self_frac) / no)

    def instructions(self) -> list[str]:
        return sorted({s for tb in self.tables for s in tb["instr"]})

    def _store(self, ti: int):
        s = self._stores.get(ti)
        if s is None:
            s = self._stores[ti] = FrameStore(self.tasks[ti], self.cams, self.frames_base)
        return s

    def _images(self, ti: int, ep: int, t: int, g: int) -> np.ndarray:
        if self.use_video:   # slow path for tests without extracted frames
            ds = self.tables[ti]["dir"]
            return np.stack([decode_video(video_path(ds, c, ep))[t] for c in self.cams])
        st = self._store(ti)
        return np.stack([st.get(c, g) for c in self.cams])

    def __getitem__(self, i: int) -> dict:
        ti, ep, t, g = (int(v) for v in self.index[i])
        tb = self.tables[ti]
        n = int(tb["lens"][ep])
        fn = getattr(self, "seg_end_fn", None)
        if fn is not None:          # primitives (policy/primitives.py): the chunk stops at the segment's end
            n = min(n, int(fn(ti, ep, t)))
        g0 = int(tb["starts"][ep])
        steps = np.arange(t, t + self.chunk)
        mask = steps < n
        rows = g0 + np.minimum(steps, n - 1)
        qs, qa = self.quant[ti] or (self._name_quant[tb["seg_name"][ep]] if self.segment_stats
                                    else self._seg_quant[tb["seg_task"][ep]])
        st_n, ac_n = qs.normalize(tb["states"][g]), qa.normalize(tb["actions"][rows])
        c = getattr(self, "clip", 0)
        if c:
            st_n, ac_n = np.clip(st_n, -c, c), np.clip(ac_n, -c, c)
        imgs = self._images(ti, ep, t, g)
        masked = False
        ms = getattr(self, "mask_store", None)
        if ms is not None and ti < self.n_atomic:
            import random
            if random.random() < self.mask_frac and ms.has(tb["task"], ep):
                # masked fine-tune (test 3): keep only robot + target object + target fixture, gray elsewhere
                from policy.masking import apply_fill, dilate
                imgs = imgs.copy()
                masked = True                    # point-map formats re-apply it (policy/variants.py)
                for k, c in enumerate(self.cams):
                    m = ms.mask(tb["task"], ep, t, c)
                    if m is not None:
                        imgs[k] = apply_fill(imgs[k], dilate(m, 2))
        return {"images": imgs,
                "state": st_n.astype(np.float32),
                "actions": ac_n.astype(np.float32),
                "mask": mask, "text": tb["instr"][ep], "task": ti, "episode": ep, "frame": t,
                "progress": np.float32(t / max(1, n - 1)), "masked": masked}

    # raw (un-normalized) access, used by tests and labeling
    def raw(self, i: int) -> dict:
        ti, ep, t, g = (int(v) for v in self.index[i])
        tb = self.tables[ti]
        n = int(tb["lens"][ep])
        rows = tb["starts"][ep] + np.minimum(np.arange(t, t + self.chunk), n - 1)
        return {"state": tb["states"][g], "actions": tb["actions"][rows]}


def collate(batch: list[dict]) -> dict:
    import torch
    out = {k: torch.as_tensor(np.stack([b[k] for b in batch])) for k in ("images", "state", "actions", "mask")}
    out["task"] = torch.as_tensor([b["task"] for b in batch])
    if "progress" in batch[0]:
        out["progress"] = torch.as_tensor(np.stack([b["progress"] for b in batch]))
    out["text"] = [b["text"] for b in batch]
    return out


def save_norm_stats(stats: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(stats, indent=1))


def load_norm_stats(path: Path) -> dict:
    return json.loads(Path(path).read_text())
