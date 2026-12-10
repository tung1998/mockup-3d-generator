"""A body whose hem corner lies under a pocket (gen0023, a hoodie: the kangaroo pocket and the hanging sleeve cover
the front's lower left corner). The bottom run's covered end is not pinned; the kept points were laid by their own
length from 0, so the first one seen - next to the OTHER corner - was pinned on the template's far corner and the
whole front twisted into a funnel (coverage 0.87, 9 folds). They are laid by where they lie along the whole run."""
import cv2
import numpy as np

from fullprint import printfile
from fullprint.geometry import build_mesh
from fullprint.layers import NAMES

# the tee template's front piece (print-templates/tee/spec.json)
BOX = (2636, 1880, 3336, 3952)
POLY = np.array([
    [3453, 2575], [3498, 2993], [3470, 3257], [3414, 3444], [3415, 5012], [4057, 5032], [5191, 5015],
    [5190, 3423], [5129, 3206], [5108, 2942], [5145, 2570], [4650, 2468], [4642, 2580], [4567, 2737],
    [4491, 2803], [4322, 2853], [4149, 2822], [4065, 2765], [3972, 2619], [3950, 2468]], np.float64)
K, OFF = 0.25, np.array([-750.0, -550.0])  # template px -> photo px


def _code(k):
    return NAMES.index(k) + 1


def _photo():
    P = POLY * K + OFF
    h, w = 900, 700
    lab = np.zeros((h, w), np.int32)
    ip = lambda a: np.rint(a).astype(np.int32)  # noqa: E731
    cv2.fillPoly(lab, [ip(P)], _code("F"))
    # the collar over the neckline (points 11..19), the sleeves beyond the armholes (0..3 the wearer's right on the
    # canvas' left, 7..10)
    cv2.polylines(lab, [ip(P[11:20])], False, _code("collar"), 14)
    for a, b, k in ((0, 4, "R"), (7, 11, "L")):
        side = P[a:b]
        out = side + (np.array([-14.0, 0.0]) if k == "R" else np.array([14.0, 0.0]))
        cv2.polylines(lab, [ip(out)], False, _code(k), 14)
    # a pocket over the bottom from the lower left corner to near the right one, the hem seen only past it
    cv2.polylines(lab, [ip(P[4:7] + [0, 8])], False, _code("hem"), 12)
    x0, y0 = P[4] + [-20, -90]
    cv2.rectangle(lab, (int(x0), int(y0)), (int(P[6][0] - 130), int(P[4][1] + 30)), _code("pocket"), -1)
    f = (lab == _code("F")).astype(np.uint8)
    cs, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    return lab, outline


def test_body_with_its_hem_corner_under_a_pocket_lies_untwisted():
    lab, outline = _photo()
    mesh = build_mesh(outline, 20, 1.0)
    T = printfile.harmonic_fit([tuple(p) for p in POLY], list(BOX), mesh, "F", labels=lab)
    assert T is not None
    tr = mesh.tris()
    d1, d2 = T[tr[:, 1]] - T[tr[:, 0]], T[tr[:, 2]] - T[tr[:, 0]]
    area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    folds = int((area * np.sign(np.median(area)) < -1e-3).sum())
    # the photo -> template map stays near the true one (photo = template x K + OFF), in photo px
    V = mesh.verts()
    err = np.hypot(*(T - (V - OFF) / K).T) * K
    # the old code: 85 folds, p90 152 px; now none, p90 ~58 (the neck's level, the covered stretch's guess)
    assert folds == 0
    assert np.percentile(err, 90) < 90
