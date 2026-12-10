"""Fingers over a cap's brim: the outline there is the fingers' edge, not the brim's (the person: "cái chỗ ngón tay
che đi mũ, lại kéo vào cho khớp là sai rồi"). occluded_loop must flag the finger notch and only it."""
import cv2
import numpy as np

from fullprint import printfile


def _loop(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0].astype(float)
    return c[::3]


def _brim(notch: bool, sewn: bool = False):
    lab = np.zeros((400, 600), np.uint8)
    cv2.ellipse(lab, (300, 120), (260, 200), 0, 0, 180, 1, -1)  # a brim: a gently bent rim, flat back edge
    lab[:120] = 0
    lab[100:120, 40:560] = 2  # the crown above its sewn back edge
    if notch:
        cv2.rectangle(lab, (380, 230), (430, 400), 0 if not sewn else 3, -1)  # a finger across the rim
    return lab


def test_finger_notch_in_a_brim_is_flagged():
    lab = _brim(True)
    xy = _loop(lab == 1)
    occ = printfile.occluded_loop(xy, lab, 1)
    assert occ.any()
    pts = xy[occ]
    assert (pts[:, 0] > 360).all() and (pts[:, 0] < 450).all()  # only round the finger
    assert ((pts[:, 0] > 385) & (pts[:, 0] < 425) & (pts[:, 1] > 225) & (pts[:, 1] < 240)).any()  # its tip


def test_gently_bent_rim_and_sewn_edges_are_not_flagged():
    lab = _brim(False)
    assert not printfile.occluded_loop(_loop(lab == 1), lab, 1).any()
    lab = _brim(True, sewn=True)  # another piece in the notch: a sewn edge, pinned as usual
    assert not printfile.occluded_loop(_loop(lab == 1), lab, 1).any()
