import numpy as np

from policy.state_log import d85_offline


def _arrays(n=60, close_at=30, padout=None, opening=None, two=None):
    a = {k: np.zeros(n) for k in ("dist", "grip", "touch", "two", "obj_dz", "coll", "cfix", "sdist")}
    a["grip"][:] = -1
    a["grip"][close_at:] = 1
    a["dist"][:] = 0.05
    a["sdist"][:] = 0.05
    a["gpos"] = np.cumsum(np.full((n, 3), 0.002), 0)          # moving 4 cm/s at 20 Hz: no hovering
    a["tpos"] = np.zeros((n, 3))
    a["opos"] = np.zeros((n, 3))
    a["padout"] = np.full(n, np.nan)
    a["opening"] = np.full(n, np.nan)
    a["padax"] = np.full((n, 3), np.nan)
    w = slice(close_at, close_at + 10)
    a["padout"][w] = padout
    a["opening"][w] = opening
    a["padax"][w] = np.stack([np.zeros(10), np.asarray(padout), np.zeros(10)], 1)
    if two is not None:
        a["two"][w] = two
    return a


def test_sink_like_close_b_exempts_b1_misses():
    # target top 0.9 cm under the pads at the first step, 3.6 cm when the fingers stop at 2.1 cm
    po = np.linspace(0.009, 0.036, 10)
    op = np.r_[np.linspace(8.6, 2.1, 9), 2.1]
    a = _arrays(padout=po, opening=op)
    assert d85_offline(a, "b")["label"] != "aim_miss"
    r = d85_offline(a, "b1")
    assert r["label"] == "aim_miss" and r["aim_step"] == 30
    assert d85_offline(a, "b3")["label"] != "aim_miss"        # stopped at 2.1 cm, not under 1 cm: b3 = b here
    assert d85_offline(a, "a")["label"] == "aim_miss"


def test_grasp_between_pads_is_not_a_miss():
    op = np.r_[np.linspace(8.0, 6.0, 5), np.full(5, 6.0)]     # stops on a 6 cm object
    a = _arrays(padout=np.zeros(10), opening=op, two=np.r_[np.zeros(4), np.ones(6)])
    for rule in ("b1", "b", "b2", "a", "c"):
        assert d85_offline(a, rule)["label"] != "aim_miss", rule


def test_height_split():
    a = _arrays(padout=np.full(10, 0.05), opening=np.full(10, 1.0))
    a["tpos"][30] = a["gpos"][30] - np.array([0.0, 0.0, 0.04])
    r = d85_offline(a, "b1")
    assert r["g_t_z_cm"] == 4.0 and r["g_t_xy_cm"] == 0.0


def test_subcounts():
    # one pad, target in the region, no lift, never two-finger
    a = _arrays(padout=np.zeros(10), opening=np.r_[np.linspace(8.0, 6.0, 5), np.full(5, 6.0)])
    a["touch"][30:] = 1
    a["dist"][:] = 0.0
    r = d85_offline(a, "b1")
    assert r["label"] == "unlabelled" and r["sub"] == "one_pad_close_no_lift"
    # never within 5 cm and moving, never closed
    b = _arrays(padout=np.full(10, np.nan), opening=np.full(10, np.nan))
    b["grip"][:] = -1
    b["dist"][:] = 0.2
    r = d85_offline(b, "b1")
    assert r["label"] == "unlabelled" and r["sub"] == "never_reached_moving"


def test_fixture_collateral_is_tag_only_and_new_subcounts():
    a = _arrays(padout=np.zeros(10), opening=np.full(10, 1.0), two=np.ones(10))   # good two-finger close
    a["grip"][45:] = -1                                    # released: not never_released
    a["cfix"][20:] = 0.05                                  # another fixture's joint moved early
    a["jmove"] = np.zeros(60); a["jmove"][35:] = 0.03      # target fixture moved partly
    a["obj_dz"][:] = np.nan
    r = d85_offline(a, "b1", has_obj=False)
    assert r["label"] == "unlabelled" and "collateral_fixture" in r["tags"]
    assert r["sub"] == "fixture_moved_partly"
    a = _arrays(padout=np.zeros(10), opening=np.full(10, 4.0), two=np.ones(10))
    a["grip"][45:] = -1
    a["jmove"] = np.zeros(60)
    a["touch"][30:45] = 1; a["obj_dz"][35:45] = 0.05       # lifted in contact, then let go (no slip: open command)
    assert d85_offline(a, "b1")["sub"] == "grasped_not_placed"


def test_libero_state_seed_is_stable():
    from policy.libero.sim import state_seed
    s = np.linspace(0, 1, 50)
    assert state_seed(s) == state_seed(s.copy()) == state_seed(s + 1e-9)
    assert state_seed(s) != state_seed(s + 1e-3)
