import cv2
import numpy as np

from fullprint.layers import NAMES
from fullprint.printfile import _body_landmarks_photo, _body_landmarks_template, _template_loop

F, C, L, R = (NAMES.index(k) + 1 for k in ("F", "collar", "L", "R"))
# a tee's front piece on the canvas: neck U, sloping shoulders, straight sides
BODY = [(40, 0), (50, 15), (60, 0), (90, 10), (85, 40), (85, 100), (15, 100), (15, 40), (10, 10)]


def test_the_framed_side_scale_is_the_width_between_the_armpits_not_the_neck():
    tl = _template_loop(BODY, (0, 0, 100, 100))
    lt = _body_landmarks_template(tl)
    assert lt is not None
    k, off = 3.0, np.array([30, 40])
    lab = np.zeros((420, 380), np.uint8)
    body = (np.array(BODY, float) * k + off).astype(np.int32)
    cv2.fillPoly(lab, [body], F)
    # a deep collar band round the neck: its run along the body is much longer than the template's neckline
    neck = (np.array([(40, 0), (50, 15), (60, 0)], float) * k + off).astype(np.int32)
    cv2.polylines(lab, [neck], False, C, 18)
    # the sleeves beside the armholes (shoulder tip down to the armpit)
    for a, b, v in (((10, 10), (15, 40), R), ((90, 10), (85, 40), L)):
        p = (np.array([a, b], float) * k + off).astype(np.int32)
        cv2.line(lab, tuple(int(x) for x in p[0] + (-6 if v == R else 6, 0)),
                 tuple(int(x) for x in p[1] + (-6 if v == R else 6, 0)), v, 10)
    cs, _ = cv2.findContours((lab == F).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    xy = max(cs, key=len)[:, 0, :].astype(float)
    lp = _body_landmarks_photo(xy, lab, F, tl, lt)
    assert lp is not None
    # the template loop is in canvas units; the photo is k px per unit
    assert abs(lp["_wscale"] - k) < 0.1 * k
    assert lp["_scale"] > 1.2 * k  # the neck run (round the deep collar) reads longer: no good for the sides
