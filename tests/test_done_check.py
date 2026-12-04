"""Done-check test helpers (policy/libero/done_check.py): frame split, answer parsing, requeue dedupe."""
import csv

import numpy as np

from policy.libero import done_check as D


def test_split_views():
    f = np.zeros((128, 256, 3), np.uint8)
    f[:, 128:] = 7
    a, b = D.split_views(f)
    assert a.shape == b.shape == (128, 128, 3) and a.max() == 0 and b.min() == 7


def test_parse_answer():
    assert D.parse_answer('{"answer": "yes"}') == 1
    assert D.parse_answer('{"answer": "No"}') == 0
    assert D.parse_answer("yes, it is") == 1
    assert D.parse_answer("maybe") is None


def test_load_rows_keeps_last(tmp_path):
    p = tmp_path / "a.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "scene", "steps_true", "success"])
        w.writeheader()
        w.writerow(dict(task=2, scene=3, steps_true="[false, false]", success=0))
        w.writerow(dict(task=2, scene=3, steps_true="[true, true]", success=1))
    r = D.load_rows([str(p)])
    assert len(r) == 1 and r[(2, 3)]["success"] == "1"
