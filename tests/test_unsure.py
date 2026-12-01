"""policy/unsure.py: signal scoring and the hand-back rule, on synthetic episodes (no simulator)."""
import numpy as np

from policy import unsure


def ep(seed, success, steps, dis, moving=True):
    sig = []
    for i, t in enumerate(range(0, steps, 8)):
        x = 0.01 * t if moving else 0.0
        sig.append({"t": t, "eef": [x, 0.0, 1.0], "grip": 0.0, "dis": dis})
    return {"task": "T", "seed": seed, "success": success, "steps": steps, "horizon": 400, "signals": sig}


def test_auroc():
    assert unsure.auroc([2, 3], [0, 1]) == 1.0
    assert unsure.auroc([1], [1]) == 0.5


def test_series_and_stall():
    e = ep(0, 0, 120, 0.3, moving=False)
    ts, v = unsure.series(e, "stall40")
    assert np.isnan(v[0]) and v[-1] == 0.0               # did not move: score 0 (the highest possible)
    ts, v = unsure.series(ep(0, 1, 120, 0.1), "stall40")
    assert v[-1] < -30                                  # moved 40 cm in 40 steps
    ts, v = unsure.series(e, "dis")
    assert np.allclose(v, 0.3)


def test_rule_separates():
    eps = [ep(s, 1, 150, 0.1) for s in range(10)] + [ep(s + 10, 0, 400, 0.5, moving=False) for s in range(10)]
    r = unsure.twofold(eps, "dis", 48, 0.1)
    assert r["succ_lost"] == 0 and r["fail_fired"] == 10 and r["median_fire_step"] == 48
    a = unsure.auc_over_time(eps, "stall40", [96])[0]
    assert a["auc"] == 1.0


def test_handback_fires():
    class FakeSig:
        prev = None
        def record(self, obs, t, chunk):
            return {"t": t, "eef": [0.0, 0.0, 1.0], "grip": 0.0}
    hb = unsure.HandBack(FakeSig(), "stall40", -0.5, 48)
    out = [hb(None, None, t) for t in range(0, 80, 8)]
    assert out[:6] == [None] * 6 and out[6] == "stuck"


def test_combo_and_cap_handback():
    eps = [ep(s, 1, 150, 0.1) for s in range(10)] + [ep(s + 10, 0, 400, 0.5, moving=False) for s in range(10)]
    r = unsure.twofold(eps, "dis+cap", 48, 0.1)
    assert r["fail_fired"] == 10 and r["succ_lost"] == 0
    hb = unsure.HandBack(None, "cap", 64, 48)
    obs = {"robot0_eef_pos": [0, 0, 1]}
    assert [hb(obs, None, t) for t in (56, 64)] == [None, "time"]
