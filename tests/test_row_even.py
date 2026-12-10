"""A body's rows down the middle: one height on the template, near one height on a front / back view. gen0030 B (a
back view, arms hanging close: the armpits pinned ~160 px low) had rows ~1.45x taller to the armpits than below and
passed at 99. row_even fails it; the 8 good bodies measured 1.02-1.14."""
import numpy as np

from fullprint import checks


def _grid(heights, cols=10):
    ys = np.r_[0, np.cumsum(heights)] + 20
    xs = np.linspace(20, 220, cols + 1)
    return np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2), cols, len(heights)


def _mask(pts):
    m = np.zeros((int(pts[:, 1].max()) + 30, 260), bool)
    m[15:, 15:226] = True
    return m


def test_even_rows_pass():
    pts, c, r = _grid([30] * 20)
    rev = checks.row_even(pts, c, r, _mask(pts))
    assert rev and rev["ratio"] < 1.05


def test_tall_top_rows_fail():
    pts, c, r = _grid([42] * 10 + [28] * 10)
    rev = checks.row_even(pts, c, r, _mask(pts))
    assert rev and rev["ratio"] > checks.ROW_EVEN_FAIL
    sc = checks.score_grid({"cols": c, "rows": r, "coverage": 1.0, "folds": 0, "row_even": rev,
                            "seam_to_edge_px": {"median": 1, "p90": 1}, "sides": {}, "print": {"piece_px": 50000}})
    assert not sc["ok"]
