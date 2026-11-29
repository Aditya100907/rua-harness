import json

import numpy as np

from policy import handoff


def test_parse_condition():
    assert handoff.parse_condition("start") == ("mid", 0.0)
    assert handoff.parse_condition("mid50") == ("mid", 0.5)
    assert handoff.parse_condition("pert25") == ("pert", 0.25)
    assert handoff.parse_condition("agent") == ("agent", 0.0)


def test_random_offset_range():
    rng = np.random.default_rng(0)
    for _ in range(200):
        d = handoff.random_offset(rng, 0.05, 0.20)
        n = np.linalg.norm(d)
        assert 0.05 - 1e-9 <= n <= 0.20 + 1e-9
        assert d[2] / n >= -0.3 - 1e-9


def test_wilson():
    lo, hi = handoff.wilson(0, 50)
    assert lo == 0 and 0 < hi < 10
    lo, hi = handoff.wilson(25, 50)
    assert lo < 50 < hi


def test_agent_offsets(tmp_path):
    d = tmp_path / "run" / "OpenDrawer_s1000"
    d.mkdir(parents=True)
    T = np.eye(4)
    T[:3, 3] = [0.2, 0.0, 1.3]
    ev = [{"kind": "sim_open", "facts": {"task": "OpenDrawer"}, "start": {"tcp": T.tolist()}},
          {"kind": "run_skill", "steps": 40},                                     # at step 0: skipped
          {"kind": "goto", "result": {"moved": True, "steps": 2}},
          {"kind": "goto", "dry_run": True, "result": {"moved": False, "steps": 9}},   # dry run: no steps
          {"kind": "run_skill", "steps": 30, "grading_only": {"success": True}}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    st = [{"step": 1, "tcp": [0.25, 0.0, 1.3], "rotvec": [0, 0, 0], "width": 0.04, "base": [0, 0, 0]},
          {"step": 2, "tcp": [0.30, 0.0, 1.3], "rotvec": [0, 0, 0], "width": 0.04, "base": [0, 0, 0]}]
    (d / "states.jsonl").write_text("\n".join(json.dumps(s) for s in st))
    out = handoff.agent_offsets(tmp_path)
    assert len(out) == 1
    o = out[0]
    assert o["agent_steps"] == 2 and o["skill_success"] is True
    assert abs(o["d_cm"] - 10.0) < 1e-6
    assert np.allclose(o["d_pos"], [0.1, 0, 0])
