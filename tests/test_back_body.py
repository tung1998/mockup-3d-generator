import cv2
import numpy as np

from fullprint import printfile as pf
from fullprint.layers import NAMES

# a body piece's outline (neck dip, shoulders, armholes, sides, hem), clockwise from the neck's left end
SHAPE = [(40, 0), (0, 10), (10, 40), (10, 100), (90, 100), (90, 40), (100, 10), (60, 0), (50, 15)]


def _dense(pts, k=20):
    pts = np.asarray(pts, float)
    out = []
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        out += [a + (b - a) * t for t in np.linspace(0, 1, k, endpoint=False)]
    return np.asarray(out)


def test_a_back_body_pairs_its_canvas_left_with_the_left_sleeve():
    c = {k: NAMES.index(k) + 1 for k in NAMES}
    tl = _dense(SHAPE) * 10
    lt = pf._body_landmarks_template(tl)
    assert lt is not None
    s = 3.0
    xy = _dense(SHAPE) * s + 50
    lab = np.zeros((500, 500), np.int32)
    cv2.fillPoly(lab, [np.round(xy).astype(np.int32)], c["B"])
    # seen from the back: the wearer's left sleeve L on the image's left, R on the right, the collar over the neck
    cv2.fillPoly(lab, [np.int32([[20, 70], [50, 80], [80, 170], [30, 170]])], c["L"])
    cv2.fillPoly(lab, [np.int32([[350, 80], [380, 70], [370, 170], [320, 170]])], c["R"])
    cv2.fillPoly(lab, [np.int32([[170, 40], [230, 40], [230, 60], [200, 100], [170, 60]])], c["collar"])
    lp = pf._body_landmarks_photo(xy, lab, c["B"], tl, lt)
    assert lp is not None
    assert xy[lp["shoulderL"], 0] < xy[lp["shoulderR"], 0]
    assert xy[lp["armpitL"], 0] < xy[lp["armpitR"], 0]


def test_a_framed_side_never_reaches_the_hem():
    assert pf.FRAMED_SEEN_MAX < 1.0
