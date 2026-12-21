"""--extra-data (R1 generated demos) on tiny synthetic hdf5 files: no simulator, no download."""
import json
import sys
import types

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("cv2")

SUITE, NAME = "libero_fake", "put_the_bowl_on_the_plate"
KEY = f"{SUITE}/{NAME}"
T = 12


def _rec(rng, n):
    img = rng.integers(0, 255, (n, 128, 128, 3), dtype=np.uint8)
    return {"actions": rng.uniform(-1, 1, (n, 7)), "states": rng.normal(size=(n, 40)),
            "ee_states": rng.normal(size=(n, 6)), "gripper_states": rng.normal(size=(n, 2)),
            "agentview_rgb": img, "eye_in_hand_rgb": img}


def _human(root, n_demos=6, seed=0):
    from policy.libero.gen_demos import write_demo
    (root / SUITE).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with h5py.File(root / SUITE / f"{NAME}_demo.hdf5", "w") as f:
        f.create_group("data").attrs["problem_info"] = json.dumps({"language_instruction": "put the bowl on the plate"})
        for i in range(n_demos):
            write_demo(f, f"demo_{i}", _rec(rng, T + i), {"model_file": "<mujoco/>"})


def _generated(root, attempts=(3, 7, 12), seed=1):
    """As gen_demos.cmd_generate writes: data attrs copied from the human file, keys demo_<attempt> (sparse)."""
    from policy.libero.gen_demos import write_demo
    (root / SUITE).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with h5py.File(root / SUITE / f"{NAME}_demo.hdf5", "w") as f:
        g = f.create_group("data")
        g.attrs["problem_info"] = json.dumps({"language_instruction": "put the bowl on the plate"})
        g.attrs["generator"] = "policy/libero/gen_demos.py"
        for a in attempts:
            write_demo(f, f"demo_{a}", _rec(rng, T + 2 + a % 3), {"model_file": "<mujoco/>", "attempt": a})


def _prims(prims, data_root, tag):
    """Labels + point maps for every demo of the task under data_root, grasp x = tag + episode (traceable)."""
    from policy.libero import prims as P
    from policy.libero.data import load_task_table
    tb = load_task_table(KEY, data_root)
    eps = {}
    for ep, n in enumerate(tb["lens"]):
        eps[ep] = {"segments": [{"name": "pick", "start": 0, "end": int(n) // 2, "target": [0.1, 0, 0], "goal": None},
                                {"name": "place", "start": int(n) // 2, "end": int(n), "target": [0.1, 0, 0.1],
                                 "goal": [0.2, 0.1, 0]}],
                   "grasp": [tag + ep, 0.0, 0.0], "place": [0.2, 0.1, 0.0]}
        fn = P.pm_file(str(prims), KEY, ep)
        fn.parent.mkdir(parents=True, exist_ok=True)
        np.save(fn, np.full((int(n), 2, 3, 128, 128), tag + ep, np.float16))
    lf = P.labels_file(str(prims), KEY)
    lf.parent.mkdir(parents=True, exist_ok=True)
    lf.write_text(json.dumps({"task": KEY, "spec": {"move": "carry"}, "text": "skill pick place object bowl to plate",
                              "episodes": eps}))


@pytest.fixture
def dirs(tmp_path):
    h, g = tmp_path / "human", tmp_path / "gen"
    _human(h)
    _generated(g)
    _prims(tmp_path / "hp", h, 0.0)
    _prims(tmp_path / "gp", g, 100.0)
    return {"h": h, "g": g, "hp": str(tmp_path / "hp"), "gp": str(tmp_path / "gp"), "empty": tmp_path / "empty"}


def _same(a, b, n_items=None):
    assert np.array_equal(a.index, b.index)
    assert json.dumps(a.norm_stats, sort_keys=True, default=str) == json.dumps(b.norm_stats, sort_keys=True, default=str)
    assert a.instructions() == b.instructions()
    for i in range(len(a)) if n_items is None else np.linspace(0, len(a) - 1, n_items).astype(int):
        np.random.seed(i)
        x = a[int(i)]
        np.random.seed(i)
        y = b[int(i)]
        for k in x:
            assert np.array_equal(np.asarray(x[k]), np.asarray(y[k])), k


@pytest.mark.parametrize("fmt", ["sentence", "points_3d_dist"])
def test_no_extra_identical(dirs, fmt):
    """(a) No --extra-data, or a folder with no file for the task: the same index, stats and samples."""
    from policy.libero.data import LiberoDataset
    kw = dict(root=dirs["h"], fmt=fmt)
    if fmt == "points_3d_dist":
        kw.update(prims_dir=dirs["hp"], holdout=46)
    a = LiberoDataset([KEY], **kw)
    b = LiberoDataset([KEY], **kw)
    dirs["empty"].mkdir()
    c = LiberoDataset([KEY], extra_root=str(dirs["empty"]), extra_prims_dir=dirs["gp"], **kw)
    _same(a, b, 12)
    _same(a, c, 12)
    assert "n_human" not in a.tables[0] and a.demo_counts() == {SUITE: [4 if fmt != "sentence" else 6, 0]}


def test_extra_counted_and_loaded(dirs):
    """(b) Generated demos follow the human ones, in demo-key order, with their own images, labels and point maps."""
    from policy.libero.data import LiberoDataset
    a = LiberoDataset([KEY], root=dirs["h"], fmt="sentence")
    b = LiberoDataset([KEY], root=dirs["h"], fmt="sentence", extra_root=str(dirs["g"]))
    tb = b.tables[0]
    assert tb["n_human"] == 6 and len(tb["lens"]) == 9
    assert tb["keys"][6:] == ["demo_3", "demo_7", "demo_12"]
    assert b.demo_counts() == {SUITE: [6, 3]}
    assert len(b) == len(a) + sum(T + 2 + x % 3 for x in (3, 7, 12))
    with h5py.File(dirs["g"] / SUITE / f"{NAME}_demo.hdf5", "r") as f:
        want = f["data/demo_7/obs/agentview_rgb"][4]
        act = f["data/demo_7/actions"][4]
    i = int(np.flatnonzero((b.index[:, 1] == 7) & (b.index[:, 2] == 4))[0])
    from policy.libero import sim
    assert np.array_equal(b[i]["images"][0], sim.upright(want, 256))
    np.testing.assert_allclose(b.raw(i)["actions"][0], act)

    c = LiberoDataset([KEY], root=dirs["h"], fmt="points_3d_dist", prims_dir=dirs["hp"], point_noise_cm=0.0,
                      extra_root=str(dirs["g"]), extra_prims_dir=dirs["gp"])
    assert c.demo_counts() == {SUITE: [6, 3]}
    assert c.plabels[0]["episodes"][7]["grasp"][0] == 101.0       # generated episode 1 (key demo_7)
    i = int(np.flatnonzero(c.index[:, 1] == 7)[0])
    assert float(c._pm(0, 7)[0, 0, 0, 0, 0]) == 101.0
    assert float(c._pm(0, 1)[0, 0, 0, 0, 0]) == 1.0
    assert c[i]["text"] == "skill pick place object bowl to plate"
    with pytest.raises(ValueError, match="extra-prims-dir"):
        LiberoDataset([KEY], root=dirs["h"], fmt="points_3d_dist", prims_dir=dirs["hp"], extra_root=str(dirs["g"]))


def test_holdout_untouched_by_extra(dirs):
    """(c) --libero-holdout cuts human demos only: the held-out human demos match a run without --extra-data, and
    every generated demo is in training."""
    from policy.libero.data import LiberoDataset
    kw = dict(root=dirs["h"], fmt="points_3d_dist", prims_dir=dirs["hp"], holdout=46)   # keeps human eps < 4
    a = LiberoDataset([KEY], **kw)
    b = LiberoDataset([KEY], extra_root=str(dirs["g"]), extra_prims_dir=dirs["gp"], **kw)
    ha = sorted({int(e) for e in a.index[:, 1]})
    hb = sorted({int(e) for e in b.index[:, 1] if e < 6})
    assert ha == hb == [0, 1, 2, 3]
    assert sorted({int(e) for e in b.index[:, 1] if e >= 6}) == [6, 7, 8]
    assert np.array_equal(b.index[: len(a.index)], a.index)        # human rows first, unchanged
    assert b.demo_counts() == {SUITE: [4, 3]}


def test_train_flag(dirs, monkeypatch, capsys):
    """train.main: without the flag no extra keys reach the dataset; with it the dilution lines are printed."""
    import policy.model
    import policy.train
    from policy.libero import train as LT
    for mod, name in ((policy.model, "build_policy"), (policy.model, "wrap_dataset"),
                      (policy.train, "RoboCasaDataset"), (policy.train, "zscore_normalizers")):
        monkeypatch.setattr(mod, name, getattr(mod, name))      # LT.main patches these globally; restore after
    monkeypatch.setenv("LIBERO_DATA", str(dirs["h"]))
    got = {}
    monkeypatch.setattr(policy.train, "main", lambda argv: got.setdefault("argv", argv))
    base = ["--suites", SUITE, "--format", "sentence", "--seed", "0"]
    LT._FMT.clear()
    LT.main(base)
    assert "extra_root" not in LT._FMT and "--extra-data" not in got["argv"]
    LT._FMT.clear()
    LT.main(base + ["--extra-data", str(dirs["g"])])
    assert LT._FMT["extra_root"] == str(dirs["g"])
    monkeypatch.setattr(LT.sim, "data_root", lambda: dirs["h"])
    LT._dataset([KEY])
    out = capsys.readouterr().out
    assert f"LIBERO demos {SUITE}: human 6 generated 3" in out and "all 9" in out
    LT._FMT.clear()


def test_prims_on_generated_file(dirs, tmp_path, monkeypatch):
    """(d) prims trace + segment read a generated-layout file through --data-root (simulator calls stubbed)."""
    from policy.libero import prims as P
    from policy.libero.data import load_task_table
    fake = types.ModuleType("libero.libero")
    fake.get_libero_path = lambda k: str(tmp_path / "bddl")
    monkeypatch.setitem(sys.modules, "libero", types.ModuleType("libero"))
    monkeypatch.setitem(sys.modules, "libero.libero", fake)
    monkeypatch.setattr(P.sim, "make_env", lambda *a, **k: types.SimpleNamespace(close=lambda: None))
    seen = []

    def fake_trace(env, demo, pm=True, **_):
        n = len(demo["states"])
        seen.append((demo.attrs["attempt"], n))
        c = np.zeros(n, bool)
        c[3:] = True
        return {"contact_target": c, "contact_other": np.zeros(n, bool),
                "target_pos": np.tile([0.5, 0.0, 0.9], (n, 1)), "eef": np.zeros((n, 3)), "n": n,
                "place_pos": np.array([0.6, 0.1, 0.9]), "base_pos": np.zeros(3), "base_rot": np.eye(3),
                "spec": json.dumps({"pred": "on", "target": "bowl_1", "place": "plate_1", "move": "carry"})}
    monkeypatch.setattr(P, "trace_demo", fake_trace)
    out = tmp_path / "gen_prims"
    P.main(["trace", "--data-root", str(dirs["g"]), "--tasks", KEY, "--out", str(out), "--no-pm"])
    assert [a for a, _ in seen] == [3, 7, 12]
    P.main(["segment", "--data-root", str(dirs["g"]), "--tasks", KEY, "--out", str(out)])
    lab = P.load_labels(str(out), KEY)
    tb = load_task_table(KEY, dirs["g"])
    assert set(lab["episodes"]) <= {0, 1, 2} and len(tb["lens"]) == 3
    assert lab["text"] == "skill pick place object bowl to plate"
    for ep, v in lab["episodes"].items():
        assert v["segments"][-1]["end"] == tb["lens"][ep]
