import numpy as np

from policy import t4_head as T


def _ep(success, H=200, t_succ=120, post=24, D=8, rng=None):
    end = t_succ + post if success else H
    st = np.arange(0, end + 1, 4)
    succ = (st >= t_succ).astype(int) if success else np.zeros(len(st), int)
    ft = np.arange(0, end, 8)
    feat = rng.normal(size=(len(ft), D)).astype(np.float16)
    if success:
        feat[ft >= t_succ, 0] += 3.0          # a visible "done" pattern after success
    sn = np.cumsum(rng.normal(scale=0.05, size=(len(ft), 16)), 0).astype(np.float32)
    return {"feat": feat, "feat_t": ft, "feat_sn": sn, "t": st, "succ": succ, "horizon": H,
            "success": int(success), "steps": t_succ if success else H}


def test_labels():
    rng = np.random.default_rng(0)
    r = T.episode_rows(_ep(True, rng=rng))
    assert (r["y"][r["t"] < 120] == 0).all()                 # running before success
    assert (r["y"][(r["t"] >= 120) & (r["t"] <= 132)] == 1).all()   # stable done once 12 more steps are seen
    f = T.episode_rows(_ep(False, rng=rng))
    assert (f["y"] == 2).all()                              # a failed episode is stuck throughout


def test_done_call_and_metrics():
    t = np.arange(0, 160, 8)
    p = (t >= 120).astype(float)
    assert T.episode_calls(p, t, 0.5) == 128               # 2 consecutive queries
    meta = [{"success": 1, "t_succ": 120, "H": 200}, {"success": 0, "t_succ": -1, "H": 200}]
    score = {0: (t, p), 1: (t, np.zeros_like(p))}
    m = T.episode_metrics([0, 1], meta, score, 0.5)
    assert m["false_done"] == 0 and m["done_recall"] == 1 and abs(m["time_saved"] - (1 - 128 / 200)) < 1e-6
    assert abs(T.auroc([0.9, 0.8], [0.1, 0.2]) - 1.0) < 1e-9
