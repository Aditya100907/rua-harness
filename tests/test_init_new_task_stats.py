"""--init-new-task-stats (R6, research 430): a task missing from the init stats gets its own q01/q99; the init's
z-score stage and the other tasks are untouched; a padded constant dim stays constant (and finite) and decodes back."""
import numpy as np

from policy import data, train


def _table(n_eps=3, length=50, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n_eps * length, 16))
    a = rng.normal(size=(n_eps * length, 12))
    s[:, 0:7] = [0, 0, 0, 0, 0, 0, 1]        # padded: identity base pose (fixed arm)
    a[:, 0:4] = 0.0                          # padded: no base motion
    a[:, 4] = -1.0                           # arm control mode
    return {"task": "RealToy", "states": s, "actions": a, "starts": np.arange(n_eps) * length,
            "lens": np.full(n_eps, length)}


def test_new_task_gets_own_quantiles(monkeypatch):
    tb = _table()
    monkeypatch.setattr(data, "load_task_table", lambda t: tb)
    init = {"per_task": {"OpenDrawer": {"state": {"q01": [0.0] * 16, "q99": [1.0] * 16},
                                        "action": {"q01": [0.0] * 12, "q99": [1.0] * 12}}},
            "zscore": {"state": {"mean": [0.1] * 16, "std": [2.0] * 16},
                       "action": {"mean": [0.2] * 12, "std": [3.0] * 12}}, "clip": 0.0}
    z_before = {k: dict(v) for k, v in init["zscore"].items()}
    old = init["per_task"]["OpenDrawer"]
    out = train.add_new_task_stats(init, ["RealToy"], None)
    assert out["zscore"] == z_before and out["per_task"]["OpenDrawer"] is old
    q = out["per_task"]["RealToy"]
    assert np.allclose(q["action"]["q01"], np.quantile(tb["actions"], 0.01, 0))
    qs, qa = data.task_quantiles(out, "RealToy")
    na, ns = qa.normalize(tb["actions"]), qs.normalize(tb["states"])
    assert np.ptp(na[:, 0:5], 0).max() == 0 and np.ptp(ns[:, 0:7], 0).max() == 0   # constant padded dims stay constant
    assert np.all(np.isfinite(na)) and np.all(np.isfinite(ns))
    assert np.allclose(qa.unnormalize(na), tb["actions"])                           # and decode back exactly


def test_episode_subset(monkeypatch):
    tb = _table()
    tb["actions"][100:150, 5] = 50.0                                  # episode 2 only
    monkeypatch.setattr(data, "load_task_table", lambda t: tb)
    st = {"per_task": {}, "zscore": {}, "clip": 0.0}
    out = train.add_new_task_stats(st, ["RealToy"], {"RealToy": [0, 1]})
    assert max(out["per_task"]["RealToy"]["action"]["q99"]) < 50.0


def test_flag_default_off():
    assert train.parse_args(["--tasks", "OpenDrawer", "--out", "x"]).init_new_task_stats is False
    assert train.parse_args(["--tasks", "OpenDrawer", "--out", "x", "--init-new-task-stats"]).init_new_task_stats


def test_init_from_loads_the_3d_distance_policy_as_is(monkeypatch):
    """points_3d_dist is a plain DEM (the target is in the image channels). --init-from used to send it to PointDEM, which
    refuses it, so the real-arm 3D fine-tune (research 430) could not start."""
    from types import SimpleNamespace
    from policy import model

    class Net:
        def to(self, dev):
            return self
    net = Net()
    monkeypatch.setattr(model, "load_policy", lambda path: net)
    for fmt in ("sentence", "kv_text", "points_2d", "sentence_pm", "points_3d_dist"):
        assert train.init_from(SimpleNamespace(init_from="x", format=fmt), "cpu") is net
