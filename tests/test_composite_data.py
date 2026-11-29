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
