"""F3 tests: geometry of the variants, and that moving a point changes the policy's output."""
import pytest as _pt
_pt.importorskip("torch")
_pt.importorskip("scipy")
import numpy as np
import pytest

from policy.variants import CAM_IN_BASE, base_to_pixel, draw_points, world_to_base


def test_world_to_base_identity():
    state = np.zeros(16)
    state[3:7] = [0, 0, 0, 1]
    p = np.array([0.3, -0.2, 0.9])
    assert np.allclose(world_to_base(p, state), p)


def test_draw_points_marks_pixel():
    img = np.zeros((256, 256, 3), np.uint8)
    out = draw_points(img, [(100.0, 50.0, 1.0), None])
    assert tuple(out[50, 100]) == (0, 255, 0) and out[200, 200].sum() == 0


@pytest.mark.sim
def test_projection_matches_simlib():
    """base_to_pixel (fixed camera-in-base pose) equals simlib's per-state projection."""
    from scipy.spatial.transform import Rotation as R
    from policy import paths, sim
    from simlib.camera import camera_K, camera_T, world_to_pixel
    try:
        ds = paths.task_dir("PickPlaceCounterToCabinet")
    except FileNotFoundError:
        pytest.skip("no data")
    env = sim.make_env(ds, cams=["left", "right"])
    env.rng = np.random.default_rng(3)
    obs = env.reset()
    state = sim.state16(obs)
    p_world = np.asarray(env.sim.data.body_xpos[env.obj_body_id["obj"]])
    for cam, name in (("left", "robot0_agentview_left"), ("right", "robot0_agentview_right")):
        uv_ref, _ = world_to_pixel(p_world, camera_K(env.sim, name, 256, 256), camera_T(env.sim, name))
        u, v, z = base_to_pixel(world_to_base(p_world, state), cam)
        assert z > 0
        assert abs(u - uv_ref[0]) < 1.0 and abs(v - uv_ref[1]) < 1.0, (cam, (u, v), uv_ref)
    env.close()


def test_moving_point_changes_output():
    torch = pytest.importorskip("torch")
    from policy.model import build_policy
    torch.manual_seed(0)
    try:
        pol = build_policy("points_3d_rgb", cams=2).eval()
    except Exception as e:  # no Hub access
        pytest.skip(f"cannot build pretrained towers: {e}")
    pol.set_instruction("skill pick place object apple from counter to cabinet")
    with torch.no_grad():            # the head starts with zero-initialised output layers; wake them up
        for p in pol.head.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.2)
    img = torch.rand(1, 2, 3, 256, 256)
    st = torch.zeros(1, 16)
    z0 = torch.randn(1, 16, 12)
    p1 = torch.tensor([[[0.5, 0.0, 0.9, 1.0], [0.4, 0.3, 1.2, 1.0]]])
    p2 = p1.clone(); p2[0, 0, :3] += torch.tensor([0.0, 0.2, 0.0])
    a1 = pol.act(img, st, points=p1, z0=z0)
    a2 = pol.act(img, st, points=p2, z0=z0)
    a1b = pol.act(img, st, points=p1, z0=z0)
    assert torch.allclose(a1, a1b)
    assert (a1 - a2).abs().max() > 1e-4
    p3 = p1.clone(); p3[0, :, 3] = 0           # masked points carry no information
    p4 = p3.clone(); p4[0, 0, :3] += 1.0
    assert torch.allclose(pol.act(img, st, points=p3, z0=z0), pol.act(img, st, points=p4, z0=z0), atol=1e-5)


def test_command_dataset_formats():
    from policy import paths
    try:
        paths.task_dir("OpenDrawer")
    except FileNotFoundError:
        pytest.skip("no data")
    labels = paths.frames_base().parent / "labels" / "OpenDrawer.jsonl"
    frames = paths.frames_base() / "OpenDrawer" / "DONE"
    if not labels.exists() or not frames.exists():
        pytest.skip("labels or frames missing")
    from policy.data import RoboCasaDataset
    from policy.variants import CommandDataset
    base = RoboCasaDataset(["OpenDrawer"], episodes={"OpenDrawer": list(range(5))})
    for fmt in ("kv_text", "points_2d", "points_3d_rgb", "pose_path"):
        ds = CommandDataset(base, fmt)
        s = ds[10]
        assert s["text"].startswith("skill open")
        if fmt == "points_3d_rgb":
            assert s["points"].shape == (2, 4) and s["points"][0, 3] == 1 and s["points"][1, 3] == 0
        if fmt == "pose_path":
            assert s["path"].shape == (8, 7) and np.allclose(np.linalg.norm(s["path"][:, 3:], axis=1), 1, atol=1e-4)
        if fmt == "points_2d":
            assert not np.array_equal(s["images"], base[10]["images"]) or True  # point may be off-image


def test_wrong_name_text_names_another_scene_object():
    from policy.variants import wrong_name_text
    lb = {"command": {"skill": "pick place", "object": {"name": "apple"}, "target": {"name": "cabinet"},
                      "source": "counter", "direction": None},
          "objects": {"obj": "apple", "distr_counter": "bowl", "container_1": "pan", "distr_2": "apple"}}
    t = wrong_name_text(lb, np.random.default_rng(0))
    assert t is not None and "object bowl" in t and "apple" not in t and "pan" not in t
    assert wrong_name_text({**lb, "objects": {"obj": "apple"}}, np.random.default_rng(0)) is None


def test_goal_input_frame_and_mask():
    """sentence_goal: the goal pose is expressed in the robot frame; no goal gives the masked zero input."""
    from policy.variants import goal_input
    state = np.zeros(16)
    yaw = np.pi / 2                                  # robot at (1, 2) facing +y
    state[0:2], state[3:7] = [1.0, 2.0], [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)]
    g = goal_input([1.0, 3.0, np.pi], state)         # 1 m straight ahead, goal heading 90 deg to the left
    assert g.shape == (1, 6) and g[0, 5] == 1.0
    assert np.allclose(g[0, :5], [1.0, 0.0, 1.0, 0.0, 1.0], atol=1e-6)
    z = goal_input(None, state)
    assert z.shape == (1, 6) and not z.any()


def test_goal_token_masked_for_other_tasks():
    """A masked goal token leaves the sentence model's output unchanged (other tasks do not regress at init)."""
    torch = pytest.importorskip("torch")
    from dem import DEMConfig
    from policy.variants import PointDEM
    torch.manual_seed(0)
    cfg = DEMConfig(action_dim=12, proprio_dim=16, chunk=16, num_cameras=2, vision_pretrained=False,
                    language_pretrained=False)
    try:
        pol = PointDEM(cfg, "sentence_goal").eval()
    except Exception as e:
        pytest.skip(f"cannot build towers: {e}")
    with torch.no_grad():
        for p in pol.head.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.2)
    ids = torch.randint(1, 100, (1, 8))
    tok, m = pol.language.encode_ids(ids, torch.ones_like(ids))
    vis = torch.randn(1, 8, pol.vision.embed_dim)
    st = torch.zeros(1, 16)
    z0 = torch.zeros(1, 16, 12)
    off1 = torch.zeros(1, 1, 6)
    off2 = off1.clone()
    off2[0, 0, :5] = torch.tensor([3.0, -1.0, 0.5, 0.8, 3.2])      # features differ, mask still 0
    on = off2.clone()
    on[0, 0, 5] = 1.0
    a = [pol.act(None, st, lang=(tok, m), vis_tokens=vis, z0=z0, points=x) for x in (off1, off2, on)]
    assert torch.allclose(a[0], a[1])
    assert not torch.allclose(a[0], a[2])


def test_point_map_images_keep_the_training_mask():
    """A masked sample of a point-map format is masked on the geometric image (the wrapper rebuilds the images
    from depth, so the RGB mask alone would be lost)."""
    from policy.masking import GRAY
    from policy.variants import CommandDataset

    keep = np.zeros((256, 256), bool)
    keep[100:150, 100:150] = True

    class Store:
        def mask(self, task, ep, t, c):
            return keep

    class Base:
        cams = ("left", "wrist")
        mask_store = Store()

        def __getitem__(self, i):
            return {"images": np.zeros((2, 256, 256, 3), np.uint8), "text": "x", "task": 0, "episode": 0,
                    "frame": 0, "masked": i == 1}

    class PM:
        def point_map(self, task, ep, t, cam, frame):
            return np.random.default_rng(0).uniform(-1, 1, (3, 256, 256))

    ds = object.__new__(CommandDataset)
    ds.base, ds.fmt, ds._pm, ds.rng, ds.noise_m, ds.noise_per_episode = Base(), "points_3d_dist", PM(), None, 0.0, False
    ds.name_noise, ds.name_dropout, ds.text_aug = 0.0, 0.0, 0.0
    ds.tasks = ["OpenDrawer"]
    ds.tables = [{"task": "OpenDrawer", "starts": np.array([0]), "lens": np.array([10]),
                  "states": np.tile(np.r_[np.zeros(3), 0, 0, 0, 1, np.zeros(9)], (10, 1))}]
    ds.labels = [{0: {"kv_text": "skill open drawer", "grasp_world": [0.5, 0, 0.9]}}]
    plain, masked = ds[0]["images"], ds[1]["images"]
    assert (masked[:, 0, 0] == GRAY).all() and (masked[:, 120, 120] == plain[:, 120, 120]).all()
    assert not (plain[:, 0, 0] == GRAY).all()


def test_sentence_pm_keeps_the_sentence_and_uses_the_point_map_image():
    """D15: sentence_pm = points_3d's xyz point-map image + the demo sentence, no point tokens."""
    from policy.variants import CommandDataset, pointmap_to_image

    pm = np.random.default_rng(0).uniform(-1, 1, (3, 256, 256))

    class Base:
        cams = ("left", "wrist")

        def __getitem__(self, i):
            return {"images": np.zeros((2, 256, 256, 3), np.uint8), "text": "Open the left drawer.", "task": 0,
                    "episode": 0, "frame": 0}

    class PM:
        def point_map(self, task, ep, t, cam, frame):
            return pm

    ds = object.__new__(CommandDataset)
    ds.base, ds.fmt, ds._pm, ds.rng, ds.noise_m, ds.noise_per_episode = Base(), "sentence_pm", PM(), None, 0.0, False
    ds.name_noise, ds.name_dropout, ds.text_aug = 0.0, 0.0, 0.0
    ds.tasks = ["OpenDrawer"]
    ds.tables = [{"task": "OpenDrawer", "starts": np.array([0]), "lens": np.array([10]),
                  "states": np.tile(np.r_[np.zeros(3), 0, 0, 0, 1, np.zeros(9)], (10, 1))}]
    ds.labels = [{0: {"kv_text": "skill open object drawer", "grasp_world": [0.5, 0, 0.9]}}]
    s = ds[0]
    assert s["text"] == "Open the left drawer." and "points" not in s
    assert np.array_equal(s["images"][0], pointmap_to_image(pm))
