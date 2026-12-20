"""T4 last round: cap, stop rule, threshold and an end-to-end fit on synthetic episodes."""
import argparse
import json

import numpy as np
import pytest

from policy import t4_head as T


def M(task="A", seed=1000, ok=1, ts=100, H=400):
    return {"task": task, "seed": seed, "H": H, "success": ok, "t_succ": ts if ok else -1, "steps": H}


def test_caps_use_dev_successes_only():
    meta = [M(seed=1000 + i) for i in range(6)] + [M(seed=1045, ts=390), M(seed=1001, ok=0), M(task="B")]
    c = T.task_caps(meta)
    assert np.allclose(c[:8], 120) and c[8] == 400          # the seed-1045 success does not move it; B has one success


def test_stop_needs_two_in_a_row_after_start():
    t = np.arange(0, 80, 8)
    p = np.array([9, 9, 0, 9, 0, 9, 9, 0, 0, 0.0])
    assert T.stop_step(p, t, 1, 0) == 8 and T.stop_step(p, t, 1, 10) == 48 and T.stop_step(p, t, 10, 0) == np.inf


def test_metrics_and_threshold():
    t = np.arange(0, 400, 8)
    meta = [M(ok=1, ts=100), M(ok=0)]
    caps = np.array([200.0, 200.0])
    sc = {0: (t, np.full(50, 2.0)), 1: (t, np.full(50, 4.0))}
    r = T.stop_metrics([0, 1], meta, caps, sc, 1.0)         # fires on both: the success is stopped before step 100
    assert r["kept_cap"] == 1 and r["kept_stuck"] == 0
    th = T.stuck_threshold([0, 1], meta, caps, sc)
    r = T.stop_metrics([0, 1], meta, caps, sc, th)
    assert th == 2 and r["kept_stuck"] == 1 and r["sum_cap"] == 1.0 and r["sum_stuck"] == pytest.approx(0.64)


def test_end_to_end_clear_signal(tmp_path, capsys):
    pytest.importorskip("torch")
    rng, X, Y, TT, EP, meta = np.random.default_rng(0), [], [], [], [], []
    for s in range(1000, 1050):
        for task in ("A", "B"):
            ok = int(rng.random() < 0.5)
            t = np.arange(0, 400, 8)
            x = rng.normal(size=(50, 4 + 32 + 17)).astype(np.float32)
            x[:, 0] += 0 if ok else 6 * (t > 40)
            y = np.where(ok, (t >= 100).astype(int), 2)
            X.append(x); Y.append(y); TT.append(t); EP.append(np.full(50, len(meta))); meta.append(M(task, s, ok))
    f = tmp_path / "d.npz"
    np.savez(f, x=np.concatenate(X), y=np.concatenate(Y), t=np.concatenate(TT), ep=np.concatenate(EP), meta=json.dumps(meta))
    T.stuck(argparse.Namespace(data=str(f), steps=150, score=True))
    r = json.loads([v for v in capsys.readouterr().out.splitlines() if v.startswith("SCORE test")][0][len("SCORE test"):])
    assert r["sum_stuck"] < 0.9 * r["sum_cap"] and r["kept_stuck"] >= r["kept_cap"] - 1


def test_threshold_has_no_upper_limit():
    """The first version searched a grid up to 8 and returned inf for confident nets (Dec 19)."""
    t = np.arange(0, 400, 8)
    meta = [M(ok=1, ts=100) for _ in range(200)] + [M(ok=0)]
    caps = np.full(201, 200.0)
    sc = {e: (t, np.full(50, 10.0 + e / 100)) for e in range(200)} | {200: (t, np.full(50, 30.0))}
    th = T.stuck_threshold(range(201), meta, caps, sc)
    r = T.stop_metrics(range(201), meta, caps, sc, th)
    assert 10 < th < 30 and r["kept_cap"] - r["kept_stuck"] == 2 and r["sum_stuck"] < r["sum_cap"]
