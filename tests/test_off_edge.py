import cv2
import numpy as np

from fullprint import pixels


def _mag(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.sqrt(sum(cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1) ** 2
                       for c in range(3)))


def _photo():
    # a bright sleeve (x < 60) on a dark backdrop, and a dimmer sleeve in shade (x >= 60) with a 2-px blend
    img = np.full((100, 120, 3), 40, np.uint8)
    img[:, :30] = 235
    img[:, 30] = 140
    img[:, 60:90] = 150
    img[:, 90] = 120
    img[:, 91] = 80
    return img


def _border(xs):
    b = np.zeros((100, 120), bool)
    for x in xs:
        b[10:90, x] = True
    return b


def test_a_border_on_a_dim_edge_is_on_its_edge():
    # the bright edge sets the global bar; the dim sleeve's border on its own blend is still on an edge
    b = _border([29, 90])
    assert (pixels.off_edge_px(_mag(_photo()), b) & b)[:, 90].sum() == 0


def test_a_border_beside_its_edge_is_flagged():
    b = _border([24, 90])  # the bright sleeve's border 6 px inside the cloth
    off = pixels.off_edge_px(_mag(_photo()), b) & b
    assert off[:, 24].sum() > 50 and off[:, 90].sum() == 0
