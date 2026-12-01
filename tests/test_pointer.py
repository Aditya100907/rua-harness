"""Pointing model (policy/pointer.py): heatmap encoding, decoding, head shapes, item selection."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")   # CI runs without torch; full runs use the dem env

from policy.pointer import GRID, Head, choose_camera, decode, items, role_text, target_map


def test_target_map_decode_roundtrip():
    for uv in [(100.3, 50.7), (3.0, 250.0), (128.0, 128.0)]:
        tm = target_map(np.array(uv))
        assert tm.shape == (GRID, GRID) and abs(tm.sum() - 1) < 1e-5
        u, v, peak = decode(torch.log(torch.from_numpy(tm) + 1e-12)[None])[0]
        assert abs(u - uv[0]) < 1.5 and abs(v - uv[1]) < 1.5 and 0 < peak <= 1


def test_head_shapes():
    h = Head(d=32, text_dim=16)
    feats = [torch.randn(2, 256, 32, 32), torch.randn(2, 512, 16, 16), torch.randn(2, 1024, 8, 8)]
    tok, m = torch.randn(2, 5, 16), torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]).bool()
    logits, vis = h(feats, tok, m, torch.tensor([0, 2]))
    assert logits.shape == (2, GRID, GRID) and vis.shape == (2,)


def test_choose_camera_and_items():
    pred = {"left": {"vis": 0.9, "peak": 0.1}, "right": {"vis": 0.5, "peak": 0.5}, "wrist": {"vis": 0.1, "peak": 0.9}}
    assert choose_camera(pred) == "right"
    assert choose_camera(pred, ("left", "wrist")) == "left"
    rows = [{"task": "OpenDrawer", "grasp_world": np.zeros(3), "place_world": None},
            {"task": "PickPlaceCounterToCabinet", "grasp_world": np.zeros(3), "place_world": np.ones(3)}]
    its = items(rows)
    assert sum(1 for i, c, r in its if i == 0) == 3 and all(r == "grasp" for i, c, r in its if i == 0)
    assert sum(1 for i, c, r in its if i == 1 and r == "place") == 3
    assert role_text("grasp", " milk ") == "grasp: milk"
