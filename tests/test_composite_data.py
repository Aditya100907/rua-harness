"""Composite demos as training data: subtask segmentation (policy/data.py label_runs, load_composite_table)."""
import numpy as np
import pytest

from policy import paths
from policy.data import keep_segment, label_runs


def test_label_runs_and_filter():
    strings = {0: "Open the drawer.", 1: "Pick the straw.", 2: "task complete", 5: "OpenDrawer", 6: "PickPlace"}
    lang = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2])
    name = np.array([5, 5, 5, 5, 6, 6, 6, 6, 6, 2, 2])
    segs = label_runs(lang, name, strings)
    assert [(s["lang"], s["start"], s["len"]) for s in segs] == [
        ("Open the drawer.", 0, 4), ("Pick the straw.", 4, 5), ("task complete", 9, 2)]
    assert [keep_segment(s) for s in segs] == [True, True, False]
    assert not keep_segment({"lang": "x", "len": 3})


try:
    HAVE = paths.task_dir("KettleBoiling") is not None
except FileNotFoundError:
    HAVE = False


@pytest.mark.skipif(not HAVE, reason="KettleBoiling composite demos not on this machine")
def test_composite_table_holds_out_eval_scenes():
    from policy.data import load_composite_table
    tb = load_composite_table("KettleBoiling", skip_episodes=range(20))
    assert min(tb["seg_episode"]) == 20
    assert len(tb["lens"]) == len(tb["starts"]) == len(tb["instr"]) == len(tb["seg_task"])
    assert (tb["starts"] + tb["lens"] <= len(tb["states"])).all()
    assert all(t in paths.ATOMIC_SEEN for t in tb["seg_task"])


def _fake_composite(n_frames=1000, moving_frames=12):
    """One composite table with two OpenDrawer segments; base dim 0 moves in only `moving_frames` frames (under
    the 1% quantile tail), dim 1 moves a lot, dim 2 never moves."""
    rng = np.random.default_rng(0)
    a = np.zeros((n_frames, 12))
    a[:moving_frames, 0] = 0.5
    a[:, 1] = rng.uniform(-1, 1, n_frames)
    a[:, 5:] = rng.normal(size=(n_frames, 7))
    s = rng.normal(size=(n_frames, 16))
    return {"task": "DeliverStraw", "composite": True, "states": s, "actions": a,
            "starts": np.array([0, 500]), "lens": np.array([500, 500]),
            "seg_name": ["OpenDrawer", "OpenDrawer"], "seg_task": ["OpenDrawer", "OpenDrawer"]}


def test_segment_stats_revive_dead_base_dim():
    from policy.data import Quantile, find_subtask_stats, subtask_stats_from_tables
    tb = _fake_composite()
    # the atomic task's statistics: base dims constant (dead), as OpenDrawer's are
    lo, hi = np.zeros(12), np.zeros(12)
    lo[5:], hi[5:] = -2, 2
    atomic = Quantile(lo, hi)
    assert not atomic.valid[0] and not atomic.valid[1]
    seg = subtask_stats_from_tables([tb])
    stats = {"per_task": {}, "segment_stats": seg}
    label, (qs, qa) = find_subtask_stats(stats, subtask="OpenDrawer")
    assert label == "per_subtask:OpenDrawer"
    assert qa.valid[0] and qa.hi[0] - qa.lo[0] > 0.4          # q01 == q99 there, so min/max is used
    assert qa.valid[1]
    assert not qa.valid[2]                                      # never moves: stays constant (restored exactly)
    # a base command round-trips instead of unnormalizing to a constant
    x = np.zeros(12); x[0] = 0.5
    assert abs(qa.unnormalize(qa.normalize(x))[0] - 0.5) < 1e-9
    assert atomic.unnormalize(atomic.normalize(x))[0] == 0.0


def test_segment_stats_lookup_and_fallback():
    from policy.data import find_subtask_stats, subtask_stats_from_tables
    seg = subtask_stats_from_tables([_fake_composite()])
    stats = {"per_task": {}, "segment_stats": seg}
    assert find_subtask_stats({"per_task": {}}, subtask="OpenDrawer") is None    # old checkpoint: atomic stats
    assert find_subtask_stats(stats, subtask="TurnOnStove") is None
    assert find_subtask_stats(stats, skill="OpenDrawer")[0] == "per_subtask:OpenDrawer"
    tb = _fake_composite(); tb["seg_name"] = ["DrawerThing", "DrawerThing"]
    seg2 = subtask_stats_from_tables([tb])
    assert find_subtask_stats({"segment_stats": seg2}, skill="OpenDrawer")[0] == "per_skill:OpenDrawer"


def test_segment_stats_sparse_dim_no_outliers():
    """A dim that is near-constant in 98% of frames and moves fully in a few: the stage-1 values stay bounded."""
    from policy.data import Quantile, segment_quantiles
    rng = np.random.default_rng(1)
    a = np.zeros((1000, 12)); a[:, 0] = rng.normal(0, 0.003, 1000); a[:8, 0] = 0.8
    q = segment_quantiles(rng.normal(size=(1000, 16)), a)["action"]
    qa = Quantile(q["q01"], q["q99"])
    assert np.abs(qa.normalize(a)[:, 0]).max() <= 1.0 + 1e-9
