"""MimicGen virtual tasks (<Task>__mg, docs/varied_starts.md): names, folder lookup, first-N episodes."""
import json

import numpy as np

from policy import paths


def _fake_lerobot(d, n_eps=5, length=6):
    import pandas as pd
    (d / "meta").mkdir(parents=True)
    (d / "data" / "chunk-000").mkdir(parents=True)
    (d / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "open the drawer"}) + "\n")
    (d / "meta" / "episodes.jsonl").write_text(
        "".join(json.dumps({"episode_index": e, "length": length}) + "\n" for e in range(n_eps)))
    for e in range(n_eps):
        pd.DataFrame({"observation.state": [np.full(16, e, np.float32)] * length,
                      "action": [np.full(12, e, np.float32)] * length,
                      "annotation.human.task_description": [0] * length}).to_parquet(
            d / "data" / "chunk-000" / f"episode_{e:06d}.parquet")


def test_names():
    assert paths.is_mg_task("OpenDrawer__mg") and not paths.is_mg_task("OpenDrawer")
    assert not paths.is_pre_task("OpenDrawer__mg") and not paths.is_mg_task("OpenDrawer__pre")
    assert paths.source_task("OpenDrawer__mg") == "OpenDrawer"


def test_task_dir_and_first_n(tmp_path, monkeypatch):
    from policy.data import load_task_table
    base = tmp_path / "data"
    human = base / "v1.0" / "pretrain" / "atomic" / "OpenDrawer" / "20250819" / "lerobot"
    mg = base / "v1.0" / "pretrain" / "atomic" / "OpenDrawer" / "20250819" / "mg" / "demo" / "2025-08-20" / "lerobot"
    _fake_lerobot(human, 2)
    _fake_lerobot(mg, 5)
    monkeypatch.setenv("RUA_DATA", str(base))
    assert paths.task_dir("OpenDrawer__mg") == mg
    assert paths.task_dir("OpenDrawer__pre") == human          # the pretrain human glob does not reach mg/
    monkeypatch.setenv("RUA_MG_EPISODES", "3")
    tb = load_task_table("OpenDrawer__mg")
    assert len(tb["lens"]) == 3 and len(tb["states"]) == 18
    assert tb["states"][:, 0].max() == 2 and tb["instr"] == ["open the drawer"] * 3


def test_train_flags():
    from policy.train import parse_args
    a = parse_args(["--out", "/tmp/x", "--mg-tasks", "OpenDrawer__mg", "--mg-episodes", "200"])
    assert a.mg_tasks == ["OpenDrawer__mg"] and a.mg_episodes == 200


def test_mg_episodes_per_task_override(monkeypatch):
    from policy import paths
    monkeypatch.setenv("RUA_MG_EPISODES", "500")
    monkeypatch.setenv("RUA_MG_EPISODES_TASK", "PickPlaceCounterToCabinet__mg=2000")
    assert paths.mg_episodes("PickPlaceCounterToCabinet__mg") == 2000
    assert paths.mg_episodes("OpenDrawer__mg") == 500
    assert paths.mg_episodes() == 500
