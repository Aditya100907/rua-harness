"""Pure parts of the R1 LIBERO demo generator (policy/libero/gen_demos.py). No LIBERO needed."""
import math

import numpy as np
import pytest

from policy.libero import gen_demos as G


def _rand_R(rng):
    return G.axisangle2mat(rng.normal(size=3))


def test_rotation_round_trips():
    rng = np.random.default_rng(0)
    for _ in range(50):
        v = rng.normal(size=3)
        v *= rng.uniform(0, 3.0) / np.linalg.norm(v)
        R = G.axisangle2mat(v)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert np.allclose(G.mat2axisangle(R), v, atol=1e-8)
        assert np.allclose(G.quat2mat(G.mat2quat(R)), R, atol=1e-10)
    assert np.allclose(G.mat2axisangle(np.eye(3)), 0)
    Rpi = G.axisangle2mat([0, 0, math.pi])
    assert math.isclose(G.rot_angle(Rpi), math.pi, abs_tol=1e-6)


def test_transfer_keeps_relative_pose():
    rng = np.random.default_rng(1)
    F_src = G.pose(rng.normal(size=3), _rand_R(rng))
    F_new = G.pose(rng.normal(size=3), _rand_R(rng))
    P = np.stack([G.pose(rng.normal(size=3), _rand_R(rng)) for _ in range(5)])
    out = G.transfer(P, F_src, F_new)
    for a, b in zip(P, out):
        assert np.allclose(G.pose_inv(F_src) @ a, G.pose_inv(F_new) @ b, atol=1e-10)


def test_transfer_pure_translation():
    F_src = G.pose([0.1, 0.0, 0.9], np.eye(3))
    F_new = G.pose([0.3, -0.2, 0.9], np.eye(3))
    P = np.stack([G.pose([0.1, 0.0, 1.0], G.axisangle2mat([0, 0, 0.3]))])
    out = G.transfer(P, F_src, F_new)
    assert np.allclose(out[0, :3, 3], [0.3, -0.2, 1.0])
    assert np.allclose(out[0, :3, :3], P[0, :3, :3])


def test_interpolate_straight_line_and_endpoints():
    T0 = G.pose([0, 0, 0], np.eye(3))
    T1 = G.pose([0.2, 0.1, -0.1], G.axisangle2mat([0, 0, 1.0]))
    n = G.interp_steps(T0, T1)
    assert n == math.ceil(max(np.linalg.norm([0.2, 0.1, -0.1]) / G.INTERP_M, 1.0 / G.INTERP_RAD))
    path = G.interpolate(T0, T1, n)
    assert len(path) == n and np.allclose(path[-1], T1, atol=1e-9)
    d = T1[:3, 3] / np.linalg.norm(T1[:3, 3])
    for k, T in enumerate(path, 1):     # positions on the segment, evenly spaced
        assert np.allclose(T[:3, 3], d * np.dot(T[:3, 3], d), atol=1e-12)
        assert np.isclose(np.linalg.norm(T[:3, 3]), k / n * np.linalg.norm(T1[:3, 3]))
        assert np.isclose(G.rot_angle(T[:3, :3]), k / n * 1.0, atol=1e-9)    # slerp: angle grows linearly
    assert G.interp_steps(T0, T0) == G.INTERP_MIN
    assert G.interp_steps(T0, G.pose([5, 0, 0], np.eye(3))) == G.INTERP_MAX


def test_source_targets_and_action_round_trip():
    rng = np.random.default_rng(2)
    pos = rng.normal(size=(4, 3))
    R = np.stack([_rand_R(rng) for _ in range(4)])
    acts = np.concatenate([rng.uniform(-0.9, 0.9, (4, 6)), np.array([[-1], [1], [1], [-1]])], 1)
    tg = G.source_targets(pos, R, acts)
    for t in range(4):
        a = G.pose_to_action(pos[t], R[t], tg[t], acts[t, 6])
        assert np.allclose(a, acts[t], atol=1e-8)


def test_pose_to_action_clips_keeping_direction():
    T = G.pose([0.5, 0.1, 0.0], G.axisangle2mat([0, 0, 2.0]))
    a = G.pose_to_action(np.zeros(3), np.eye(3), T, 0.3)
    assert np.isclose(np.abs(a[:3]).max(), 1.0) and np.allclose(a[:3] / a[0], [1, 0.2, 0])
    assert np.isclose(a[5], 1.0) and np.allclose(a[3:5], 0)
    assert a[6] == 1.0 and G.pose_to_action(np.zeros(3), np.eye(3), T, -0.2)[6] == -1.0


@pytest.mark.parametrize("m,b", [(0.0, "0-10"), (0.0999, "0-10"), (0.10, "10-20"), (0.1999, "10-20"),
                                 (0.20, "20-30"), (0.2999, "20-30"), (0.303, "20-30"), (0.32, ">30"),
                                 (None, "none"), (float("nan"), "none")])
def test_disp_bin(m, b):
    assert G.disp_bin(m) == b


def test_sample_offsets_hit_the_wanted_bin():
    rng = np.random.default_rng(3)
    for i in range(30):
        off = G.sample_offsets(["plate_1", "bowl_1", "box_1"], "bowl_1", i, rng)
        assert set(off) == {"plate_1", "bowl_1", "box_1"}
        assert G.disp_bin(float(np.linalg.norm(off["bowl_1"]))) == G.bin_for_attempt(i)[2]
        assert all(np.linalg.norm(v) <= G.MAX_DISP_M for v in off.values())


def test_layout_seed_stable_and_distinct():
    a = G.layout_seed(0, "libero_spatial/x", 3)
    assert a == G.layout_seed(0, "libero_spatial/x", 3)
    assert len({a, G.layout_seed(0, "libero_spatial/x", 4), G.layout_seed(1, "libero_spatial/x", 3),
                G.layout_seed(0, "libero_object/x", 3)}) == 4


def test_leakage_guard_distance():
    lay = {"bowl_1": [0.0, 0.0], "plate_1": [0.1, 0.1]}
    near = {"objects": {"bowl_1": [0.03, 0.0], "plate_1": [0.1, 0.14]}}     # both within 5 cm (max 4 cm)
    one_far = {"objects": {"bowl_1": [0.0, 0.0], "plate_1": [0.1, 0.3]}}    # plate 20 cm away
    other = {"task": "libero_goal/t", "objects": {"bowl_1": [0.0, 0.0], "plate_1": [0.1, 0.1]}}
    assert np.isclose(G.layout_distance(lay, near["objects"]), 0.04)
    assert np.isclose(G.layout_distance(lay, one_far["objects"]), 0.2)
    assert G.layout_distance(lay, {"cup_1": [0, 0]}) == float("inf")
    d, i = G.nearest_eval(lay, [one_far, near, other], task="libero_spatial/t")
    assert np.isclose(d, 0.04) and i == 1 and G.leaks(d)
    d, i = G.nearest_eval(lay, [one_far, other], task="libero_spatial/t")
    assert np.isclose(d, 0.2) and i == 0 and not G.leaks(d)
    assert G.nearest_eval(lay, None) == (None, None) and not G.leaks(None)


def test_reach_check():
    base = np.array([-0.66, 0.0, 0.91])
    assert G.in_reach(base + [0.6, 0.0, 0.2], base)
    assert not G.in_reach(base + [1.2, 0.0, 0.2], base)          # too far
    assert not G.in_reach(base + [-0.4, 0.0, 0.2], base)         # behind the base
    assert not G.in_reach(base + [0.05, 0.0, 0.40], base)        # inside the shoulder


def test_support_groups():
    mov = ["plate_1", "bowl_1", "bowl_2", "cookie_box_1", "bowl_3"]
    z = {"plate_1": 0.90, "bowl_1": 0.93, "bowl_2": 0.92, "cookie_box_1": 0.90, "bowl_3": 0.95}
    touch = {("plate_1", "table"), ("bowl_1", "plate_1"), ("bowl_2", "wooden_cabinet_1"),
             ("table", "cookie_box_1"), ("bowl_3", "cookie_box_1")}
    r = G.support_groups(mov, z, touch)
    assert r == {"plate_1": "plate_1", "bowl_1": "plate_1", "bowl_2": None, "cookie_box_1": "cookie_box_1",
                 "bowl_3": "cookie_box_1"}


def test_new_collisions():
    before = {("bowl_1", "plate_1"), ("plate_1", "table")}
    now = {("plate_1", "bowl_1"), ("bowl_2", "table"), ("cookie_box_1", "bowl_2"), ("robot", "bowl_1")}
    assert G.new_collisions(now, before) == [("bowl_1", "robot"), ("bowl_2", "cookie_box_1")]


def test_owner_and_task_kind():
    objs, fix = ["akita_black_bowl_1", "akita_black_bowl_2", "plate_1"], ["wooden_cabinet_1", "main_table"]
    assert G.owner_of("akita_black_bowl_1_main", objs, fix) == "akita_black_bowl_1"
    assert G.owner_of("akita_black_bowl_2_main", objs, fix) == "akita_black_bowl_2"
    assert G.owner_of("wooden_cabinet_1_cabinet_top", objs, fix) == "wooden_cabinet_1"
    assert G.owner_of("gripper0_leftfinger", objs, fix) == "robot"
    assert G.owner_of("main_table", objs, fix) == "table" and G.owner_of("table", objs, fix) == "table"
    assert G.owner_of("world", objs, fix) == "world"
    assert G.task_kind([["On", "a", "b"]]) == "pick_place"
    assert G.task_kind([["In", "a", "b_contain_region"]]) == "pick_place"
    assert G.task_kind([["Open", "c"], ["In", "a", "c_region"]]) == "mixed"
    assert G.task_kind([["Turnon", "flat_stove_1"]]) == "articulated"


def test_yield_table_and_grid():
    rows = [{"task": "t", "attempt": 0, "disp_bin": "0-10", "kept": True},
            {"task": "t", "attempt": 1, "disp_bin": "10-20", "kept": False},
            {"task": "t", "attempt": 2, "disp_bin": "10-20", "kept": True},
            {"task": "u", "attempt": None, "disp_bin": "none", "kept": False}]
    tab = G.yield_table(rows)
    assert tab == {"t": {"0-10": [1, 1], "10-20": [1, 2], "all": [2, 3]}}
    im = G.grid([np.full((4, 5, 3), k, np.uint8) for k in range(1, 6)], cols=4)
    assert im.shape == (8, 20, 3) and im[0, 0, 0] == 1 and im[4, 0, 0] == 5 and im[4, 5, 0] == 0
    assert G.pick_frames(100, 8)[0] == 0 and G.pick_frames(100, 8)[-1] == 99 and G.pick_frames(3, 8) == [0, 1, 2]


def test_written_demo_reads_with_our_loader(tmp_path):
    h5py = pytest.importorskip("h5py")
    from policy.libero import sim
    from policy.libero.data import load_task_table
    task = "libero_spatial/fake_task"
    p = tmp_path / f"{task}_demo.hdf5"
    p.parent.mkdir(parents=True)
    n = 7
    rec = {"actions": np.zeros((n, 7)), "states": np.zeros((n, 50)),
           "ee_states": np.ones((n, 6)), "gripper_states": np.full((n, 2), 0.04), "joint_states": np.zeros((n, 7)),
           "agentview_rgb": np.zeros((n, 128, 128, 3), np.uint8), "eye_in_hand_rgb": np.zeros((n, 128, 128, 3), np.uint8)}
    with h5py.File(p, "w") as f:
        f.create_group("data").attrs["problem_info"] = '{"language_instruction": "pick up the bowl"}'
        G.write_demo(f, "demo_3", rec, {"model_file": "<mujoco/>", "displacement_cm": {"bowl_1": 12.5}})
        G.write_demo(f, "demo_11", rec, {"model_file": "<mujoco/>"})
    tb = load_task_table(task, root=tmp_path)
    assert tb["keys"] == ["demo_3", "demo_11"] and list(tb["lens"]) == [n, n]
    assert tb["states"].shape == (2 * n, sim.STATE_DIM) and tb["actions"].shape == (2 * n, sim.ACTION_DIM)
    assert tb["instr"][0] == "pick up the bowl"
    with h5py.File(p, "r") as f:
        d = f["data/demo_3"]
        assert d.attrs["model_file"] == "<mujoco/>" and d.attrs["num_samples"] == n and d["dones"][-1] == 1
        assert '"bowl_1": 12.5' in d.attrs["displacement_cm"]


def test_owner_of_floor_is_support():
    from policy.libero.gen_demos import owner_of
    assert owner_of("floor", ["milk_1"], []) == "table"
    assert owner_of("main_table_top", ["milk_1"], []) == "table"
    assert owner_of("milk_1_main", ["milk_1"], []) == "milk_1"


def test_next_bin_fills_lowest():
    assert G.next_bin({}, 0) == "0-10"
    assert G.next_bin({"0-10": 2, "10-20": 2, "20-30": 1}, 0) == "20-30"
    assert G.next_bin({"0-10": 1, "10-20": 1, "20-30": 1}, 4) == "10-20"


def test_knocked():
    I = np.eye(3)
    before = {"a": (np.zeros(3), I), "b": (np.zeros(3), I), "c": (np.zeros(3), I)}
    tilt = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # 90 deg about x
    assert G.knocked(before, {"a": (np.array([0.1, 0, 0]), I), "b": (np.zeros(3), I), "c": (np.zeros(3), I)}, {"a"}) is None
    assert G.knocked(before, {"a": (np.zeros(3), I), "b": (np.array([0.04, 0, 0]), I), "c": (np.zeros(3), I)}, set())[0] == "b"
    assert G.knocked(before, {"a": (np.zeros(3), I), "b": (np.zeros(3), I), "c": (np.zeros(3), tilt)}, set())[0] == "c"
    assert G.knocked(before, {"a": (np.array([0.02, 0, 0]), I), "b": (np.zeros(3), I), "c": (np.zeros(3), I)}, set()) is None
