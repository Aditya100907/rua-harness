import numpy as np

from policy.masking import _key, apply_fill, dilate, iou, parse_names


def test_parse_names():
    assert parse_names("Pick the honey bottle from the counter and place it in the cabinet.") == ("honey bottle", "cabinet")
    assert parse_names("Open the right drawer.") == (None, "drawer")
    assert parse_names("Press the start button on the microwave.") == (None, "microwave")
    assert parse_names("Pick the mug from the toaster oven and place it on the counter.") == ("mug", "counter")
    assert parse_names("Open the toaster oven door.")[1] == "toaster oven"


def test_dilate_and_fill():
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    d = dilate(m, 1)
    assert d.sum() == 5 and d[3, 4] and d[4, 5] and not d[3, 3]
    img = np.full((9, 9, 3), 7, np.uint8)
    out = apply_fill(img, d)
    assert (out[4, 4] == 7).all() and (out[0, 0] == 128).all()
    assert iou(m, d) == 0.2


def test_key_unique():
    c = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [-1, -1, -1]])
    assert len(np.unique(_key(c))) == 5
