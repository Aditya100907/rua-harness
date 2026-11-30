import numpy as np

from policy import presearch


def test_base_goals_start_frame():
    st = np.zeros(16)
    st[3:7] = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]     # yaw 90 deg
    g = presearch.base_goals(st)
    assert len(g) == len(presearch.BASE_OFFSETS)
    assert np.allclose(g[0], [0, 0, np.pi / 2])
    assert np.allclose(g[1][:2], [-0.10, 0.0], atol=1e-9)         # 10 cm left of a robot facing +y is -x
    assert np.allclose(g[3][:2], [0.0, -0.10], atol=1e-9)         # 10 cm back


def test_phrasings_keep_sentence_first_and_distinct():
    rng = np.random.default_rng(0)
    p = presearch.phrasings("OpenDrawer", "Open the left drawer.", rng)
    assert p[0] == "Open the left drawer." and len(p) == presearch.K_PHRASE and len(set(p)) == len(p)
    p2 = presearch.phrasings("OpenDrawer", "Open the left drawer.", np.random.default_rng(0))
    assert p == p2
    m = presearch.phrasings("TurnOnMicrowave", "Press the start button on the microwave.", np.random.default_rng(1))
    assert len(set(m)) == len(m) >= 3


def test_choose():
    assert presearch.choose([0.3, 0.1, 0.2], "min", np.random.default_rng(0)) == 1
    ks = {presearch.choose([0.3, 0.1, 0.2], "rand", np.random.default_rng(s)) for s in range(30)}
    assert ks == {0, 1, 2}
