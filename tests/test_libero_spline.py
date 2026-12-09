"""B-spline glue (policy/libero/spline_glue.py): layout mapping, fit/decode round trip through Xiatao's code
(imported by path; skipped when the clone is absent), token stats, and the trainer/runner hooks."""
import inspect

import numpy as np
import pytest

from policy.libero import spline_glue as SG


def test_layout_round_trip():
    a = np.random.uniform(-1, 1, (20, 7))
    assert np.allclose(SG.from12(SG.to12(a)), a)
    assert (SG.to12(a)[:, 4] == -1).all() and (SG.to12(a)[:, :4] == 0).all()


def test_fit_decode_round_trip():
    if not SG._repo().exists():
        pytest.skip("spline clone not present")
    t = np.linspace(0, 1, 40)[:, None]
    a = np.concatenate([0.3 * np.sin(3 * t), 0.2 * np.cos(2 * t), 0.1 * t, np.zeros((40, 3)),
                        np.where(t > 0.5, 1.0, -1.0)], 1)
    tok = SG.fit(a)
    assert tok.shape == (SG.N_CTRL, SG.TOKEN_DIM)
    out = SG.decode(tok)
    assert abs(len(out) - 40) <= 1
    n = min(len(out), 40)
    assert np.abs(np.cumsum(out[:n, :3], 0)[-1] - np.cumsum(a[:n, :3], 0)[-1]).max() < 0.05
    assert set(np.unique(out[:, 6])) <= {-1.0, 1.0}


def test_token_stats_round_trip(tmp_path):
    toks = np.random.randn(50, SG.N_CTRL, SG.TOKEN_DIM)
    st = SG.TokenStats.from_tokens(toks)
    st.save(tmp_path)
    st2 = SG.TokenStats.load(tmp_path)
    assert np.allclose(st2.unnormalize(st2.normalize(toks[0])), toks[0], atol=1e-4)


def test_hooks():
    from policy.libero import eval as E
    from policy.libero import train as T
    assert "--libero-spline" in inspect.getsource(T.main)
    assert "spline_stats.json" in inspect.getsource(E.LiberoPolicyRunner.__init__)
