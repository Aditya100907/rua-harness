"""LIBERO sentence_pm (matched sentence arm for arm A): format accepted by train, eval branch and --log-eef exist."""
import inspect

from policy.libero import eval as E
from policy.libero import train as T


def test_build_accepts_sentence_pm():
    src = inspect.getsource(T._build_policy)
    assert '"sentence_pm"' in src


def test_eval_has_pm_images_and_log_eef():
    assert hasattr(E.LiberoPolicyRunner, "pm_images")
    assert "eef" in inspect.signature(E.run_episode).parameters
    assert "--log-eef" in inspect.getsource(E.main)


def test_dataset_sentence_pm_images(monkeypatch, tmp_path):
    import numpy as np
    from policy.libero.data import LiberoDataset
    ds = LiberoDataset.__new__(LiberoDataset)
    ds.cams, ds.size = ["agentview", "wrist"], 64
    pm = np.random.uniform(-1, 1, (1, 2, 3, 128, 128)).astype(np.float32)
    ds._pm = lambda ti, ep: pm
    im = ds._pm_images(0, 0, 0)
    assert im.shape == (2, 64, 64, 3) and im.dtype == np.uint8
