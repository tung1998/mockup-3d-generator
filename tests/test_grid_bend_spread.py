"""grid_edit ops bend / spread (the step-3 editor's "Cong / giãn"): symmetric, the run's ends kept."""
import numpy as np
import pytest

from fullprint import checks, printfile

COLS, ROWS = 6, 4


def flat():
    return printfile.grid_st(COLS, ROWS) * (600, 400)


def test_bend_bows_every_row_symmetrically_ends_kept():
    P, rep = checks.grid_ops(flat(), COLS, ROWS, [{"op": "bend", "axis": "rows", "amount": 0.1, "falloff": 0}])
    G, F = P.reshape(ROWS + 1, COLS + 1, 2), flat().reshape(ROWS + 1, COLS + 1, 2)
    dy = G[..., 1] - F[..., 1]
    assert np.allclose(dy[:, 0], 0) and np.allclose(dy[:, -1], 0)  # ends kept
    assert np.allclose(dy[:, 3], 60)  # the middle: 0.1 x the 600 px chord, down
    assert np.allclose(dy[:, 1], dy[:, 5]) and np.allclose(G[..., 0], F[..., 0])  # symmetric, no slide
    assert rep[0]["max_shift_px"] == 60.0


def test_spread_grows_the_middle_cells_and_shrinks_the_ends():
    P, _ = checks.grid_ops(flat(), COLS, ROWS, [{"op": "spread", "axis": "cols", "amount": 0.5, "falloff": 0}])
    G = P.reshape(ROWS + 1, COLS + 1, 2)
    h = np.diff(G[:, 2, 1])  # one column's cell heights, top to bottom
    assert h[1] > 100 * 1.2 and h[0] < 100 * 0.8 and np.isclose(h[0], h[-1]) and np.isclose(h.sum(), 400)


def test_block_and_falloff():
    P, _ = checks.grid_ops(flat(), COLS, ROWS, [{"op": "bend", "axis": "cols", "amount": 0.1,
                                                 "cols": [2, 4], "falloff": 2}])
    dx = (P - flat()).reshape(ROWS + 1, COLS + 1, 2)[2, :, 0]
    assert np.allclose(dx[2:5], 40) and 0 < dx[1] < 40 and 0 < dx[0] < dx[1]  # neighbours follow, fading


def test_bad_values_are_errors():
    with pytest.raises(ValueError):
        checks.grid_ops(flat(), COLS, ROWS, [{"op": "spread", "axis": "rows", "amount": 1.2}])
    with pytest.raises(ValueError):
        checks.grid_ops(flat(), COLS, ROWS, [{"op": "bend", "axis": "diag", "amount": 0.1}])
    with pytest.raises(ValueError):
        checks.grid_ops(flat(), COLS, ROWS, [{"op": "bend", "axis": "rows", "amout": 0.1}])


def test_straighten_takes_the_bow_back_out():
    # the person: "cong, duỗi" - rows bent by a fit straightened again, the nodes keeping their place along the row
    bent, _ = checks.grid_ops(flat(), COLS, ROWS, [{"op": "bend", "axis": "rows", "amount": 0.1, "falloff": 0}])
    back, rep = checks.grid_ops(bent, COLS, ROWS, [{"op": "straighten", "axis": "rows", "falloff": 0}])
    assert np.allclose(back, flat(), atol=1e-6) and rep[0]["op"] == "straighten"
    half, _ = checks.grid_ops(bent, COLS, ROWS, [{"op": "straighten", "axis": "rows", "amount": 0.5, "falloff": 0}])
    G0, G1, Gh = (x.reshape(ROWS + 1, COLS + 1, 2) for x in (flat(), bent, half))
    assert np.isclose(Gh[1, 3, 1] - G0[1, 3, 1], (G1[1, 3, 1] - G0[1, 3, 1]) / 2)


def test_dome_swells_the_middle_and_keeps_the_rim():
    # the person: "hiệu ứng cầu" - a sphere seen face on: the middle squares bigger, those toward the rim smaller
    cols, rows = 10, 10
    P0 = printfile.grid_st(cols, rows) * (500, 500)
    P, rep = checks.grid_ops(P0, cols, rows, [{"op": "dome", "amount": 0.4, "falloff": 0}])
    G0, G = P0.reshape(rows + 1, cols + 1, 2), P.reshape(rows + 1, cols + 1, 2)
    w = np.diff(G[5, :, 0])
    assert w[4] > 50 * 1.2 and w[0] < 50  # middle cell wider, rim cell narrower than the flat 50 px
    assert np.allclose(G[0], G0[0]) and np.allclose(G[:, 0], G0[:, 0])  # the block's border stays
    assert np.allclose(G[5, 5], G0[5, 5])  # the middle stays
    pinch, _ = checks.grid_ops(P0, cols, rows, [{"op": "dome", "amount": -0.4, "falloff": 0}])
    assert np.diff(pinch.reshape(rows + 1, cols + 1, 2)[5, :, 0])[4] < 50
    with pytest.raises(ValueError):
        checks.grid_ops(P0, cols, rows, [{"op": "dome", "amount": 1.5}])
    with pytest.raises(ValueError):
        checks.grid_ops(P0, cols, rows, [{"op": "dome", "amount": 0.3, "axis": "rows"}])


def test_dome_on_a_coarse_grid_makes_it_finer_and_curves_the_lines():
    # the person on the cap's crown: "đường dẫn không cong ... ít điểm quá": a 6 x 6 grid domed only moved its nodes
    # apart, the lines between them stayed straight. With refine the lattice is split first (>= WARP_MIN_CELLS cells
    # across the block) and the lines bow
    cols = rows = 6
    xs, ys = np.meshgrid(np.linspace(0, 600, cols + 1), np.linspace(0, 600, rows + 1))
    P0 = np.c_[xs.ravel(), ys.ravel()]
    P, rep = checks.grid_ops(P0, cols, rows, [{"op": "dome", "amount": 0.4, "falloff": 0}], refine=True)
    nc, nr = rep[0]["lattice"]
    assert nc >= checks.WARP_MIN_CELLS and nr >= checks.WARP_MIN_CELLS
    G = P.reshape(nr + 1, nc + 1, 2)
    row = G[nr // 4]  # a row between the middle and the rim bows: its y not on one straight line
    assert np.ptp(row[:, 1]) > 10
    # the old nodes' places on the refined lattice keep the rim (the ellipse's corners never move)
    assert np.allclose(G[0, 0], [0, 0]) and np.allclose(G[-1, -1], [600, 600])
    # without refine the old behaviour (same size)
    Q, rep2 = checks.grid_ops(P0, cols, rows, [{"op": "dome", "amount": 0.4, "falloff": 0}])
    assert len(Q) == len(P0) and "lattice" not in rep2[0]


def test_refine_lattice_keeps_old_nodes_and_curves_between():
    cols, rows = 2, 2
    P = np.array([[0, 0], [50, 20], [100, 0], [0, 50], [50, 70], [100, 50], [0, 100], [50, 120], [100, 100]], float)
    R = checks.refine_lattice(P, cols, rows, 4, 4).reshape(9, 9, 2)
    assert np.allclose(R[::4, ::4].reshape(-1, 2), P)
    # between x 0 and 50 on the top row the curve rises above the chord (y of the chord at x 25: 10)
    assert R[0, 2, 1] > 10
