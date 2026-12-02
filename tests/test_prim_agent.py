import numpy as np
import pytest

pytest.importorskip("scipy")
from policy.prim_agent import DIRS, TARGETS, direction_vec, schema  # noqa: E402
from policy.primitives import PRIMS  # noqa: E402


def _obs(yaw_deg):
    from scipy.spatial.transform import Rotation as R
    return {"robot0_base_quat": R.from_euler("z", yaw_deg, degrees=True).as_quat()}


def test_directions_follow_base_yaw():
    o = _obs(90)                                   # robot faces world +y
    assert np.allclose(direction_vec(o, "away_from_robot"), [0, 1, 0], atol=1e-9)
    assert np.allclose(direction_vec(o, "toward_robot"), [0, -1, 0], atol=1e-9)
    assert np.allclose(direction_vec(o, "left"), [-1, 0, 0], atol=1e-9)
    assert np.allclose(direction_vec(o, "up"), [0, 0, 1])
    assert direction_vec(o, "none") is None


def test_schema_enums():
    it = schema()["properties"]["plan"]["items"]["properties"]
    assert it["primitive"]["enum"] == list(PRIMS)
    assert it["target"]["enum"] == list(TARGETS) and it["direction"]["enum"] == list(DIRS)
