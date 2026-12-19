"""Twin-distractor data (policy/twin_data.py): XML surgery, state mapping, virtual task paths.
No simulator or dataset needed except where marked."""
import numpy as np
import pytest

from policy import paths
from policy import twin_data as td

XML = """<mujoco><worldbody>
  <body name="robot"><joint name="j0" type="hinge"/><geom name="r_g" size="0.1"/></body>
  <body name="obj_main" pos="1 0 0"><geom name="obj_g0" size="0.05" mesh="obj_M_vis"/>
    <body name="obj_M_Lid"><geom name="obj_g1" size="0.02"/></body>
    <joint name="obj_joint0" type="free"/><site name="obj_default_site"/></body>
  <body name="door"><joint name="d0" type="slide"/><geom name="d_g" size="0.1"/></body>
</worldbody></mujoco>"""


def test_twin_xml_copies_body_with_new_names():
    import xml.etree.ElementTree as ET
    out = td.twin_xml(XML, [0.5, 0.2, 0.9], [1, 0, 0, 0])
    root = ET.fromstring(out)
    wb = root.find("worldbody")
    bodies = [b.get("name") for b in wb if b.tag == "body"]
    assert bodies == ["robot", "obj_main", "door", "twin_main"]        # appended last
    tw = wb[-1]
    names = [e.get("name") for e in tw.iter() if e.get("name")]
    assert names == ["twin_main", "twin_g0", "twin_M_Lid", "twin_g1", "twin_joint0", "twin_default_site"]
    assert tw.find("geom").get("mesh") == "obj_M_vis"                 # mesh reference shared, not renamed
    assert [float(v) for v in tw.get("pos").split()] == [0.5, 0.2, 0.9]
    # the source body is untouched
    src = next(b for b in wb if b.get("name") == "obj_main")
    assert src.get("pos") == "1 0 0"


def test_state_map_by_joint_name():
    # stock: j0 hinge (q0, v0), obj free (q1..7, v1..6), d0 slide (q8, v7)
    old = {"j0": (0, 1, 0, 1), "obj_joint0": (1, 7, 1, 6), "d0": (8, 1, 7, 1)}
    # new layout with the twin inserted in the middle (worst case) to check name-based mapping
    new = {"j0": (0, 1, 0, 1), "obj_joint0": (1, 7, 1, 6), "twin_joint0": (8, 7, 7, 6), "d0": (15, 1, 13, 1)}
    twin_q = np.array([5, 6, 7, 1, 0, 0, 0.0])
    m = td.StateMap(old, new, 9, 8, 16, 14, twin_q, "twin_joint0")
    q = np.arange(9) + 100.0
    v = np.arange(8) + 200.0
    s = np.concatenate([[3.5], q, v])
    out = m(s)
    assert out[0] == 3.5
    q2, v2 = out[1:17], out[17:]
    assert q2[0] == 100 and np.all(q2[1:8] == q[1:8]) and q2[15] == 108
    assert np.all(q2[8:15] == twin_q)
    assert v2[0] == 200 and np.all(v2[1:7] == v[1:7]) and v2[13] == 207
    assert np.all(v2[7:13] == 0)


def test_state_map_rejects_missing_joint():
    old = {"j0": (0, 1, 0, 1), "gone": (1, 1, 1, 1)}
    new = {"j0": (0, 1, 0, 1), "twin_joint0": (1, 7, 1, 6)}
    with pytest.raises(ValueError):
        td.StateMap(old, new, 2, 2, 8, 7, np.zeros(7), "twin_joint0")


def test_virtual_task_paths():
    assert paths.source_task(td.TASK) == td.SOURCE
    assert paths.source_task("OpenDrawer") == "OpenDrawer"
    try:
        src = paths.task_dir(td.SOURCE)
    except FileNotFoundError:
        pytest.skip("no PickPlaceCounterToCabinet demos on this machine")
    assert paths.task_dir(td.TASK) == src


def test_yaw_quat_composition_keeps_upright():
    q0 = np.array([1.0, 0, 0, 0])
    q = td._qmul(td._yaw_quat(np.pi / 2), q0)
    assert np.allclose(q, [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])


def test_swap_state_exchanges_free_poses():
    mujoco = pytest.importorskip("mujoco")
    xml = """<mujoco><worldbody>
      <body name="arm"><joint name="hinge" type="hinge"/><geom size="0.1"/></body>
      <body name="obj_main" pos="0 0 0"><freejoint name="obj_joint0"/><geom size="0.02"/></body>
      <body name="twin_main" pos="1 0 0"><freejoint name="twin_joint0"/><geom size="0.02"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    s = np.arange(1 + m.nq + m.nv, dtype=np.float64)
    out = td.swap_state(m, s)
    a, b = 1 + td._free_qpos_adr(m, "obj_main"), 1 + td._free_qpos_adr(m, "twin_main")
    assert np.array_equal(out[a:a + 7], s[b:b + 7]) and np.array_equal(out[b:b + 7], s[a:a + 7])
    keep = np.ones(len(s), bool); keep[a:a + 7] = keep[b:b + 7] = False
    assert np.array_equal(out[keep], s[keep])                 # time, robot joints, velocities untouched
    assert np.array_equal(td.swap_state(m, out), s)           # swapping twice is the identity


def test_twin_position_raises_without_twin():
    # mj_name2id gives -1 for a missing body; body_xpos[-1] used to return the last body silently
    import types
    import mujoco
    m = mujoco.MjModel.from_xml_string(XML.replace(' mesh="obj_M_vis"', ""))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    env = types.SimpleNamespace(sim=types.SimpleNamespace(model=types.SimpleNamespace(_model=m),
                                                          data=types.SimpleNamespace(body_xpos=d.xpos)))
    with pytest.raises(KeyError):
        td.twin_position(env)
    m2 = mujoco.MjModel.from_xml_string(td.twin_xml(XML.replace(' mesh="obj_M_vis"', ""), [0.5, 0.2, 0.9], [1, 0, 0, 0]))
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    env.sim.model._model, env.sim.data.body_xpos = m2, d2.xpos
    assert np.allclose(td.twin_position(env), [0.5, 0.2, 0.9])


def test_twin_depth_links_demos_without_a_twin_and_labels_follow_the_folder(tmp_path, monkeypatch):
    """T3b: demos with no twin reuse the source depth (no simulator), and the twin labels are written from the label
    folder they are asked for (labels_center), points unchanged."""
    import json
    from policy import extract_frames, rerender
    frames, depth, labels = tmp_path / "frames", tmp_path / "depth", tmp_path / "labels_center"
    (frames / td.TASK).mkdir(parents=True); labels.mkdir()
    (frames / td.TASK / "twin_meta.jsonl").write_text(
        json.dumps({"episode": 0, "has_twin": False}) + "\n" +
        json.dumps({"episode": 1, "has_twin": True, "twin_pos": [1, 2, 3], "category": "cheese"}) + "\n")
    (labels / f"{td.SOURCE}.jsonl").write_text("".join(
        json.dumps({"episode": e, "task": td.SOURCE, "grasp_world": [e, 0, 0]}) + "\n" for e in (0, 1)))
    monkeypatch.setattr(paths, "task_dir", lambda t, base=None: tmp_path)
    monkeypatch.setattr(extract_frames, "episode_lengths", lambda ds: [3, 3])
    with pytest.raises(FileNotFoundError):
        td.depth([0], depth, frames)
    src = rerender.episode_file(depth, td.SOURCE, 0)
    src.parent.mkdir(parents=True); src.write_bytes(b"x")
    assert td.depth([0], depth, frames) == [{"episode": 0, "linked": True}]
    assert rerender.episode_file(depth, td.TASK, 0).read_bytes() == b"x"
    assert td.twin_labels(labels, frames) == 2
    out = [json.loads(l) for l in open(labels / f"{td.TASK}.jsonl")]
    assert out[1]["grasp_world"] == [1, 0, 0] and out[1]["twin_world"] == [1, 2, 3] and not out[0]["has_twin"]
