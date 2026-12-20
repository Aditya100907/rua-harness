import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("n1", "scripts/n1_gate_a.py")
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)


def row(seed, ends, closed=False, dist=0.2, **kw):
    return {"task": "T", "seed": seed, "closed_before": closed, "dist_target": dist, "ends": ends, **kw}


def test_spread_reach_phase_and_episode_median():
    wide = [[0, 0, 0], [0.1, 0, 0]]                    # spread 5 cm for both samples
    rows = [row(1, wide), row(1, wide), row(2, [[0, 0, 0], [0.02, 0, 0]]),
            row(3, wide, closed=True), row(4, wide, dist=0.03)]     # last two not reach phase
    r = N.a1(rows)
    assert r["states"] == 3 and r["episodes"] == 2
    assert np.isclose(r["p90_pooled_cm"], 5.0) and np.isclose(r["p90_ep_median_cm"], 3.0)


def test_a0_drops_base_moves_and_splits_late():
    rows = [row(1, [[0, 0, 0]], a0_pred=[0, 0, 0], a0_actual=[0.01, 0, 0], a0_base_move=0.0),
            row(1, [[0, 0, 0]], a0_pred=[0, 0, 0], a0_actual=[0.5, 0, 0], a0_base_move=0.05),
            row(2, [[0, 0, 0]], a0_pred=[0, 0, 0], a0_actual=[0.03, 0, 0], a0_base_move=0.0, a0_late=True)]
    r = N.a0(rows)
    assert r["early"]["n"] == 1 and r["early"]["dropped_base"] == 1 and np.isclose(r["early"]["median_cm"], 1.0)
    assert r["late"]["n"] == 1 and np.isclose(r["late"]["median_cm"], 3.0)


def test_a2_any_sample_nearer_pointed():
    rows = [row(1, [[0, 0, 0], [0.9, 0, 0]], g_cmd=[1, 0, 0], g_true=[0, 0, 0]),
            row(2, [[0, 0, 0]], g_cmd=[1, 0, 0], g_true=[0, 0, 0])]
    assert N.a2(rows) == {"states": 2, "any_nearer_pointed": 1, "share": 0.5}
