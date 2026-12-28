"""RUA_RESUME: a requeued eval skips (task, seed) episodes already written to its shard CSV."""
import csv


def test_done_seeds(tmp_path, monkeypatch):
    from policy.eval import done_seeds
    out = tmp_path / "shard0.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["task", "seed", "success"])
        w.writeheader()
        w.writerow({"task": "OpenDrawer", "seed": 1000, "success": 1})
        w.writerow({"task": "OpenDrawer", "seed": 1012, "success": 0})
        w.writerow({"task": "OpenCabinet", "seed": 1024, "success": 1})
        fh.write("OpenDrawer,1036,")              # cut off mid-write: no success value
    monkeypatch.delenv("RUA_RESUME", raising=False)
    assert done_seeds(out, "OpenDrawer") == set()
    monkeypatch.setenv("RUA_RESUME", "1")
    assert done_seeds(out, "OpenDrawer") == {1000, 1012}
    assert done_seeds(tmp_path / "missing.csv", "OpenDrawer") == set()


def test_empty_csv_gets_a_header(tmp_path):
    from policy.eval import needs_header
    f = tmp_path / "shard0.csv"
    assert needs_header(f)
    f.touch()
    assert needs_header(f)
    f.write_text("task,seed,success\n")
    assert not needs_header(f)
