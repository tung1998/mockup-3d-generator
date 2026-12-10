"""The seam a few px OUT of the piece is the seam allowance (gen0027 R, the person's grid laid by eye 3-6 px out round
the sleeve's form): the print past the edge is cut off unseen. The same offset INSIDE prints the template's edge."""
import numpy as np

from fullprint import checks, printfile


def _grid(x0, y0, x1, y1, cols=10, rows=10):
    st = printfile.grid_st(cols, rows)
    return np.c_[x0 + st[:, 0] * (x1 - x0), y0 + st[:, 1] * (y1 - y0)]


def _mask():
    m = np.zeros((300, 300), bool)
    m[60:240, 60:240] = True
    return m


def test_seam_just_outside_counts_as_on_the_edge():
    c = checks.grid_check(_grid(55, 55, 245, 245), 10, 10, _mask())  # 5 px out all round
    assert c["seam_to_edge_px"]["median"] <= 1.0
    assert checks.score_grid(c)["ok"]


def test_seam_inside_still_off():
    c = checks.grid_check(_grid(65, 65, 235, 235), 10, 10, _mask())  # 5 px in all round
    assert c["seam_to_edge_px"]["median"] >= 4.0


def test_far_outside_still_off():
    c = checks.grid_check(_grid(45, 45, 255, 255), 10, 10, _mask())  # 15 px out
    assert c["seam_to_edge_px"]["median"] >= 8.0
