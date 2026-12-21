"""Train DEM (sentence or points_2d format) on LIBERO demos, reusing `policy.train` unchanged.

`policy.train.main` is run with two substitutions: the dataset is `LiberoDataset` (agentview + wrist,
8-number state, 7-number action) and the policy is built with `DEMConfig(action_dim=7, proprio_dim=8)`.
Everything else (optimizer, schedule, bf16, checkpoints, --resume, --max-hours, norm_stats.json,
train_log.csv) is the RoboCasa code path. Runs in the `envs/libero` env (DEM is installed there) or
in `envs/dem` (needs only h5py and opencv; no simulator).

    python -m policy.libero.train --suites libero_spatial --steps 30000 --out RUN_DIR [policy.train args]

Generated demos (R1): --extra-data DIR (one folder, <suite>/<task>_demo.hdf5 as gen_demos.py writes) appends each
selected task's generated demos after its human ones (same --suites and --task-filter; tasks with no file there get
none). --libero-holdout cuts human demos only. points_3d_dist and sentence_pm also need --extra-prims-dir (prims
trace + segment run on DIR). Without --extra-data the dataset and every batch are unchanged.
"""
from __future__ import annotations

import argparse
import sys

from policy.libero import sim


_SPLINE: dict = {}


def _build_policy(fmt: str = "sentence", cams: int = 2, offline: bool = False, freeze_vision: bool = False,
                  dispersive_weight: float = 0.25, ratio_r_eq_t: float = 0.5,
                  head_size: str = "new100m"):
    """Same as policy.model.build_policy, with LIBERO's action and state sizes. points_2d is plain DEM
    (only the inputs change: kv_text and marks on the agentview image)."""
    from dem import DEM, DEMConfig
    if fmt not in ("sentence", "points_2d", "points_3d_dist", "sentence_pm"):
        raise ValueError("LIBERO training supports the sentence, points_2d, points_3d_dist and sentence_pm formats")
    if _SPLINE:     # B-spline pilot: the head predicts K x 13 spline tokens instead of 16 x 7 actions
        from policy.libero.spline_glue import N_CTRL, TOKEN_DIM
        adim, chunk = TOKEN_DIM, N_CTRL
    else:
        adim, chunk = sim.ACTION_DIM, 16
    return DEM(DEMConfig(action_dim=adim, proprio_dim=sim.STATE_DIM, chunk=chunk, num_cameras=cams,
                         freeze_vision=freeze_vision, vision_pretrained=not offline,
                         language_pretrained=not offline, dispersive_weight=dispersive_weight,
                         ratio_r_eq_t=ratio_r_eq_t, head_size=head_size))


_FMT: dict = {}


def _dataset(tasks, cams=sim.DEFAULT_CAMS, norm_stats=None, episodes=None, use_video=False, **_):
    from policy.libero.data import LiberoDataset
    ds = LiberoDataset(tasks, cams=tuple(cams), norm_stats=norm_stats, episodes=episodes, **_FMT)
    c = ds.demo_counts()        # dilution: demos the training index uses, after holdout and label filtering
    for suite, (h, g) in c.items():
        print(f"LIBERO demos {suite}: human {h} generated {g}", flush=True)
    h, g = sum(v[0] for v in c.values()), sum(v[1] for v in c.values())
    print(f"LIBERO demos total: human {h} generated {g} all {h + g} (generated share {g / max(1, h + g):.3f})"
          f" | extra-data {_FMT.get('extra_root')} extra-prims-dir {_FMT.get('extra_prims_dir')}", flush=True)
    return ds


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--suites", nargs="+", default=["libero_spatial"])
    ap.add_argument("--libero-labels", default=None, help="points_2d labels folder (policy.libero.label_points)")
    ap.add_argument("--task-filter", default="", help="regex: keep only matching '<suite>/<task>' keys")
    ap.add_argument("--prims-dir", default=None, help="policy.libero.prims output (traces with point maps, labels)")
    ap.add_argument("--libero-primitives", action="store_true", help="arm P: train on primitive segments")
    ap.add_argument("--libero-spline", action="store_true", help="B-spline pilot: K x 13 spline tokens of the "
                    "remaining primitive segment as the target (policy/libero/spline_glue.py); needs --libero-primitives")
    ap.add_argument("--libero-holdout", type=int, default=0, help="last N demos per task left out (points_3d_dist)")
    ap.add_argument("--extra-data", default=None, help="generated demos folder (<suite>/<task>_demo.hdf5), added "
                    "after the human demos of each selected task; never held out")
    ap.add_argument("--extra-prims-dir", default=None, help="policy.libero.prims output for --extra-data "
                    "(points_3d_dist, sentence_pm)")
    a, rest = ap.parse_known_args(argv)
    fp = argparse.ArgumentParser(add_help=False)
    fp.add_argument("--format", default="sentence")
    fp.add_argument("--mark-radius", type=int, default=4)
    fp.add_argument("--point-noise-cm", type=float, default=2.0)
    fa, _ = fp.parse_known_args(rest)       # also passed on to policy.train (it records them in config.json)
    _FMT.update(fmt=fa.format, labels_dir=a.libero_labels, mark_radius=fa.mark_radius)
    if fa.format == "points_3d_dist":
        _FMT.update(prims_dir=a.prims_dir, primitives=a.libero_primitives, holdout=a.libero_holdout,
                    point_noise_cm=fa.point_noise_cm)
        if a.libero_spline:
            op = argparse.ArgumentParser(add_help=False)
            op.add_argument("--out", default=None)
            _FMT.update(spline=True, spline_out=op.parse_known_args(rest)[0].out)
            _SPLINE["on"] = True
    if fa.format == "sentence_pm":       # arm A's demos and holdout, point-map images, sentence command
        _FMT.update(prims_dir=a.prims_dir, holdout=a.libero_holdout)
    if a.extra_data:     # only set with the flag, so runs without it build the dataset exactly as before
        _FMT.update(extra_root=a.extra_data, extra_prims_dir=a.extra_prims_dir)
    from policy.libero.data import suite_tasks
    tasks = [t for s in a.suites for t in suite_tasks(s)]
    if a.task_filter:
        import re
        tasks = [t for t in tasks if re.search(a.task_filter, t)]
    if not tasks:
        raise FileNotFoundError(f"no LIBERO demos for {a.suites} under {sim.data_root()}")
    if "--cams" not in rest:
        rest += ["--cams", *sim.DEFAULT_CAMS]
    import policy.model
    import policy.train
    policy.model.build_policy = _build_policy
    policy.model.wrap_dataset = lambda ds, args: ds      # LiberoDataset builds the command itself
    policy.train.RoboCasaDataset = _dataset
    if _SPLINE:     # the tokens are standardized in the dataset: identity stage-2 action normalizer, 13 columns
        import numpy as np
        from dem import Normalizer
        from policy.libero.spline_glue import TOKEN_DIM
        zs = policy.train.zscore_normalizers

        def _z(stats, zs=zs):
            _, p = zs(stats)
            return Normalizer.from_mean_std(np.zeros(TOKEN_DIM), np.ones(TOKEN_DIM)), p
        policy.train.zscore_normalizers = _z
    print(f"LIBERO training on {len(tasks)} tasks from {a.suites}", flush=True)
    policy.train.main(["--tasks", *tasks, *rest])


if __name__ == "__main__":
    main()
