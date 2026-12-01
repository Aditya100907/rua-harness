"""Light CI (.github/workflows/tests.yml) installs numpy, scipy and pytest only. A test that needs a package from
the full dem env (torch, MuJoCo, RoboCasa, OpenCV, pandas, h5py) skips there instead of failing; any other
import error still fails."""
import pytest

HEAVY = {"torch", "mujoco", "robocasa", "robosuite", "cv2", "pandas", "h5py", "dem"}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    exc = outcome.excinfo
    if exc is not None and issubclass(exc[0], ModuleNotFoundError):
        name = (getattr(exc[1], "name", "") or "").split(".")[0]
        if name in HEAVY:
            outcome.force_exception(pytest.skip.Exception(f"needs {name} (full dem env)", _use_item_location=True))
