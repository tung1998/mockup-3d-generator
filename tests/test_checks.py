"""fullprint/checks.py: the step checks and the grid tools (synthetic, no AI)."""
import numpy as np

from fullprint import checks, printfile


def _grid(x0, y0, x1, y1, cols=10, rows=10):
    st = printfile.grid_st(cols, rows)
    return np.c_[x0 + st[:, 0] * (x1 - x0), y0 + st[:, 1] * (y1 - y0)]


def _mask(x0, y0, x1, y1, size=(300, 300)):
    m = np.zeros(size, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_grid_on_the_piece_passes_and_reports_sides():
    m = _mask(50, 60, 250, 260)
    c = checks.grid_check(_grid(50, 60, 250, 260), 10, 10, m)  # a band-like piece: its box should sit on the edge
    assert c["ok"] and c["coverage"] > 0.99 and c["folds"] == 0
    assert c["seam_to_edge_px"]["median"] <= 1.5
    assert {"left", "right", "top", "bottom"} <= set(c["sides"])


def test_an_offset_grid_is_flagged_with_the_shift_to_fix_it():
    m = _mask(50, 60, 250, 260)
    c = checks.grid_check(_grid(70, 60, 270, 260), 10, 10, m)  # 20 px too far right
    assert not c["ok"] and c["uncovered_px"] > 0
    assert c["sides"]["left"]["shift"][0] < -15  # move left


def test_snap_and_move_bring_the_grid_onto_the_piece():
    m = _mask(50, 60, 250, 260)
    P = _grid(62, 70, 262, 270)  # 12 / 10 px off
    snapped, rep = checks.grid_ops(P, 10, 10, [{"op": "snap", "max_px": 30}], m)
    assert rep[0]["found"] > 0
    after = checks.grid_check(snapped, 10, 10, m)
    assert after["seam_to_edge_px"]["median"] < 3 and after["folds"] == 0
    moved, _ = checks.grid_ops(P, 10, 10, [{"op": "move", "dx": -12, "dy": -10, "falloff": 0}])
    assert np.allclose(moved, _grid(50, 60, 250, 260))
    one, rep = checks.grid_ops(P, 10, 10, [{"op": "move", "cols": [0, 0], "rows": [0, 10], "dx": 5, "falloff": 0}])
    assert rep[0]["nodes"] == 11 and np.allclose(one[1::11], P[1::11])


def test_seam_target_is_cut_to_the_box_and_to_the_visible_front():
    seam = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 1.3], [0.1, 1.3]])  # runs past the box (a sweat's hem rib)
    t = checks.target_st(seam)
    assert t[:, 1].max() <= 1.0 + 1e-6 and t[:, 0].min() >= 0.09
    v = checks.target_st(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), vis=0.5)
    assert 0.2 < v[:, 0].min() < 0.3 and 0.7 < v[:, 0].max() < 0.8
    assert np.allclose(checks.target_st(None, 0.5)[:, 0].min(), 0.25)


def test_white_check_flags_print_left():
    orig = np.full((200, 200, 3), 120, np.uint8)
    orig[40:160, 40:160] = (200, 30, 30)
    white = np.full((200, 200, 3), 120, np.uint8)
    white[40:160, 40:160] = 240
    g = np.zeros((200, 200), bool)
    g[40:160, 40:160] = True
    assert checks.white_check(orig, white, g)["colour_left"] == 0
    white[80:120, 80:120] = (30, 30, 200)  # a print patch left
    c = checks.white_check(orig, white, g)
    assert c["colour_left"] > 0.05 and not c["ok"]


def test_cover_reaches_a_bare_corner_without_folding():
    mask = _mask(50, 50, 250, 250)
    P = _grid(50, 50, 250, 250)
    P[0] = (62, 62)  # the top-left corner pulled in: a bare wedge of the piece
    before = checks.grid_check(P, 10, 10, mask)
    Q, rep = checks.grid_ops(P, 10, 10, [{"op": "cover", "cols": [0, 1], "rows": [0, 1], "max_px": 16}], mask)
    after = checks.grid_check(Q, 10, 10, mask)
    assert after["uncovered_px"] < before["uncovered_px"] / 3
    assert after["folds"] == 0 and rep[0]["nodes"] >= 1
