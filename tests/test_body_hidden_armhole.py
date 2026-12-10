"""A front whose one armhole is hidden all the way (gen0028: long hair over one shoulder, no sleeve px touching the
body on that side). The photo landmarks came back None, so the body fell back to the old row fit and the template's
neckline sat ~150 px off the photo's neck (F 0). The hidden side's shoulder tip and armpit are now the seen side's
mirrored about the neck's middle, its stretch left free."""
import cv2
import numpy as np

from fullprint import printfile
from fullprint.geometry import build_mesh
from tests.test_body_covered_corner import BOX, K, OFF, POLY, _code


def _photo():
    P = POLY * K + OFF
    lab = np.zeros((900, 700), np.int32)
    ip = lambda a: np.rint(a).astype(np.int32)  # noqa: E731
    cv2.fillPoly(lab, [ip(P)], _code("F"))
    cv2.polylines(lab, [ip(P[11:20])], False, _code("collar"), 14)
    cv2.polylines(lab, [ip(P[0:4] + np.array([-14.0, 0.0]))], False, _code("R"), 14)  # only the canvas-left sleeve
    cv2.polylines(lab, [ip(P[4:7] + [0, 8])], False, _code("hem"), 12)
    f = (lab == _code("F")).astype(np.uint8)
    cs, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return lab, max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)


def test_a_hidden_armhole_still_lays_the_neckline_on_the_neck():
    lab, outline = _photo()
    mesh = build_mesh(outline, 20, 1.0)
    T = printfile.body_harmonic_fit([tuple(p) for p in POLY], list(BOX), mesh, "F", lab)
    assert T is not None  # the old code: None (no landmarks), the old row fit instead
    V = mesh.verts()
    err = np.hypot(*(T - (V - OFF) / K).T) * K
    neck = (lab == _code("collar"))
    near_neck = np.array([neck[max(0, int(y) - 10):int(y) + 10, max(0, int(x) - 10):int(x) + 10].any() for x, y in V])
    assert np.median(err[near_neck]) < 20  # ~14 px (the neck's level row), against ~150 px off on gen0028
    tr = mesh.tris()
    d1, d2 = T[tr[:, 1]] - T[tr[:, 0]], T[tr[:, 2]] - T[tr[:, 0]]
    area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    assert int((area * np.sign(np.median(area)) < -1e-3).sum()) <= 2  # of ~1.5k triangles (gen0028: 0 folds)
