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


def test_first_delta_and_exact_threshold():
    import numpy as np
    from policy import t4_head as h
    x = np.array([[1., 5.], [3., 5.], [10., 5.], [14., 5.]], np.float32)
    z = h.add_first_delta(x, np.array([0, 0, 1, 1]), 1)
    assert z[:, 2].tolist() == [0, 2, 0, 4] and z.shape == (4, 3)
    rng = np.random.default_rng(0)
    meta = [{"success": 0, "H": 80, "t_succ": -1} for _ in range(40)]
    score = {e: (np.arange(10) * 8, rng.random(10)) for e in range(40)}
    th = h.exact_threshold(range(40), meta, score)
    assert h.episode_metrics(list(range(40)), meta, score, th)["false_done"] == 0.05      # 2 of 40, not more


def test_fit2_learns_a_clear_signal(tmp_path, capsys):
    import argparse
    import json
    import numpy as np
    from policy import t4_head as h
    rng = np.random.default_rng(0)
    X, Y, T, E, meta = [], [], [], [], []
    for e, seed in enumerate(s for s in range(1000, 1050) for _ in range(4)):
        ok, n = e % 2, 12
        t = np.arange(n) * 8
        x = rng.normal(size=(n, 8 + 17)).astype(np.float32)
        x[:, 0] += 50 * rng.normal()                       # scene offset: only the change within the episode matters
        if ok:
            x[9:, 0] += 12
        X.append(x); T.append(t); E.append(np.full(n, e))
        Y.append(np.where(np.arange(n) >= 9, 1, 0) if ok else np.full(n, 2))
        meta.append({"run": "r", "task": "OpenDrawer", "seed": seed, "H": 200, "success": ok, "t_succ": 72 if ok else -1})
    np.savez(tmp_path / "d.npz", x=np.concatenate(X), y=np.concatenate(Y), t=np.concatenate(T), ep=np.concatenate(E), meta=json.dumps(meta))
    h.fit2(argparse.Namespace(data=str(tmp_path / "d.npz"), out=str(tmp_path / "p.npz"), steps=3000))
    h.score2(argparse.Namespace(data=str(tmp_path / "d.npz"), pred=str(tmp_path / "p.npz"), variant="linear"))
    line = [q for q in capsys.readouterr().out.splitlines() if q.startswith("SCORE test")][0]
    r = json.loads(line.split("linear ", 1)[1])
    assert r["done_recall"] > 0.8 and r["false_done"] <= 0.15


def test_demo_frames_and_rows():
    import numpy as np
    from policy import t4_head as h
    fr, lab = h.demo_frames(200)
    assert fr[0] == 0 and fr == sorted(set(fr)) and fr[-1] == 198
    assert all((k >= 185) == bool(q) for k, q in zip(fr, lab)) and sum(lab) == 4
    assert max(k for k, q in zip(fr, lab) if not q) <= 176
    assert h.demo_frames(20)[0][0] == 0
    # same layout as a rollout query: feat, sn, change, t/H, then the change since the first query
    feat, sn = np.arange(6.).reshape(3, 2), np.arange(48.).reshape(3, 16)
    z = h.demo_rows(feat, sn, [0, 8, 16], np.stack([sn[0]] * 3), 100)
    roll = np.concatenate([feat, sn, sn - sn[0], np.array([[0], [.08], [.16]])], 1).astype(np.float32)
    assert np.allclose(z, h.add_first_delta(roll, np.zeros(3, int), roll.shape[1] - 17))


def test_fit3_uses_demo_signal(tmp_path, capsys):
    import argparse
    import json
    import numpy as np
    from policy import t4_head as h
    rng = np.random.default_rng(0)
    X, Y, T, E, meta = [], [], [], [], []
    for e, seed in enumerate(s for s in range(1000, 1050) for _ in range(4)):
        ok, n = e % 2, 12
        x = rng.normal(size=(n, 24 + 17)).astype(np.float32)      # 24 = 8 vision + 16 state
        if ok:
            x[9:, 0] += 6
        X.append(x); T.append(np.arange(n) * 8); E.append(np.full(n, e))
        Y.append(np.where(np.arange(n) >= 9, 1, 0) if ok else np.full(n, 2))
        meta.append({"run": "r", "task": "OpenDrawer", "seed": seed, "H": 200, "success": ok, "t_succ": 72 if ok else -1})
    np.savez(tmp_path / "d.npz", x=np.concatenate(X), y=np.concatenate(Y), t=np.concatenate(T), ep=np.concatenate(E), meta=json.dumps(meta))
    xd = rng.normal(size=(400, 41 + 24)).astype(np.float32)
    yd = np.arange(400) % 2
    xd[yd == 1, 0] += 6; xd[yd == 1, 41] += 6
    np.savez(tmp_path / "m.npz", x=xd, y=yd, task=np.array(["OpenDrawer"] * 400))
    h.fit3(argparse.Namespace(data=str(tmp_path / "d.npz"), demo=[str(tmp_path / "m.npz")], steps=300, score=True))
    out = capsys.readouterr().out.splitlines()
    r = json.loads([q for q in out if q.startswith("SCORE test")][0].split("demos ", 1)[1])
    assert r["done_recall"] > 0.8 and r["false_done"] <= 0.15
