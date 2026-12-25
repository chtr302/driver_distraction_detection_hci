"""--rotate: a camera mounted sideways or upside down must still give the models an upright face."""
import numpy as np
import pytest

from wakeguard.app import rotate_frame


def frame():
    img = np.zeros((4, 6, 3), np.uint8)  # 4 rows x 6 columns, marker in the top-left corner
    img[0, 0] = 255
    return img


@pytest.mark.parametrize("deg,shape,corner", [
    (0, (4, 6, 3), (0, 0)),     # unchanged
    (90, (6, 4, 3), (0, 3)),    # clockwise: top-left goes to top-right
    (180, (4, 6, 3), (3, 5)),   # upside down: top-left goes to bottom-right
    (270, (6, 4, 3), (5, 0)),   # counter-clockwise: top-left goes to bottom-left
])
def test_rotation(deg, shape, corner):
    out = rotate_frame(frame(), deg)
    assert out.shape == shape and out.flags["C_CONTIGUOUS"]
    assert tuple(np.argwhere(out[..., 0] == 255)[0]) == corner
