"""fullprint/surface.py: a bent tube's flat print runs along it, and its sides unwrap round a cylinder."""
import cv2
import numpy as np

from fullprint import surface


def test_a_bent_sleeve_is_laid_along_its_centre_line():
    m = np.zeros((400, 400), np.uint8)
    cv2.line(m, (60, 60), (200, 200), 1, 60)      # down to the elbow
    cv2.line(m, (200, 200), (360, 120), 1, 60)    # the forearm turned back up
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], -1).astype(float)[::50]
    uv = surface.unwrap(m > 0, pts, toward=(40, 40))
    assert uv is not None
    # u (along) grows from the shoulder end to the far end, whatever the bend
    near_shoulder = np.linalg.norm(pts - (70, 70), axis=1).argmin()
    near_wrist = np.linalg.norm(pts - (350, 125), axis=1).argmin()
    assert uv[near_wrist, 1] - uv[near_shoulder, 1] > 300
    # across the sleeve: centre ~0, the sides unwrapped wider than their photo distance
    s, v = surface._project(pts, surface.centre_line(m > 0, (40, 40)))
    side = np.abs(v) > 20
    assert (np.abs(uv[side, 0]) >= np.abs(v[side]) - 1).all()


def test_a_short_wide_flap_stays_flat():
    m = np.zeros((300, 300), np.uint8)
    m[100:200, 80:220] = 1
    pts = np.array([[100.0, 120.0], [200.0, 180.0]])
    assert surface.unwrap(m > 0, pts, toward=(150, 0)) is None
