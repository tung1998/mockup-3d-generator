"""Step 3 grid with inserted / removed lines: PrintGrid.us / vs (uneven column / row fractions) reach grid_st, the
render's grid_map and the checks (printfile.grid_spacing)."""
import numpy as np
import pytest

from fullprint import printfile
from fullprint.service import _split_fracs
from fullprint.template import PrintGrid


def _pts(us, vs, w=200.0, h=300.0):
    return [(u * w, v * h) for v in vs for u in us]


def test_print_grid_checks_the_fractions():
    us, vs = [0, 0.25, 0.4, 1], [0, 0.5, 1]
    g = PrintGrid(kind="tee", cols=3, rows=2, points=_pts(us, vs), us=us, vs=vs)
    assert g.us == us
    for bad in ([0, 0.5, 1], [0, 0.6, 0.4, 1], [0.1, 0.2, 0.3, 1], [0, 0.2, 0.3, 0.9]):
        with pytest.raises(ValueError):
            PrintGrid(kind="tee", cols=3, rows=2, points=_pts(us, vs), us=bad)


def test_grid_st_takes_the_spacing():
    us, vs = [0, 0.1, 1], [0, 0.7, 1]
    assert np.allclose(printfile.grid_st(2, 2)[:3, 0], [0, 0.5, 1])
    assert np.allclose(printfile.grid_st(2, 2, us, vs)[:3, 0], us)
    with printfile.grid_spacing(us, vs):
        st = printfile.grid_st(2, 2)
        assert np.allclose(st[:3, 0], us) and np.allclose(st[::3, 1], vs)
        assert np.allclose(printfile.grid_st(3, 3)[:4, 0], [0, 1 / 3, 2 / 3, 1])  # another lattice: even
    assert np.allclose(printfile.grid_st(2, 2)[:3, 0], [0, 0.5, 1])


class _Square:  # a mesh: the piece's uv square laid on a 200 x 300 photo box
    def uvs(self):
        return np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)

    def tris(self):
        return np.array([[0, 1, 2], [0, 2, 3]])

    def verts(self):
        return self.uvs() * (200.0, 300.0)


def test_an_inserted_line_keeps_the_render():
    """The render's map (grid_map) of a grid with a column inserted at u 0.3, its nodes on the edges they cross:
    the same as the even grid's when the spacing is given, off without it."""
    us, vs = [0, 0.3, 0.5, 1], [0, 0.5, 1]
    pts = np.asarray(_pts(us, vs))
    even = printfile.grid_map(np.asarray(_pts([0, 0.5, 1], vs)), 2, 2, _Square(), grid=9)
    with printfile.grid_spacing(us, vs):
        got = printfile.grid_map(pts, 3, 2, _Square(), grid=9)
    assert np.abs(got - even).max() < 1e-6
    assert np.abs(printfile.grid_map(pts, 3, 2, _Square(), grid=9) - even).max() > 0.02


def test_split_fracs():
    assert _split_fracs([0, 0.2, 1], 2, 4) == pytest.approx([0, 0.1, 0.2, 0.6, 1])
    assert _split_fracs(None, 2, 4) is None
    assert _split_fracs([0, 0.2, 1], 2, 3) is None
    assert _split_fracs([0, 0.2, 1], 2, 2) == [0, 0.2, 1]


def test_save_and_undo_keep_the_spacing(tmp_path):
    """_grid_save puts the grid before (with its us / vs) on the undo list; grid_undo brings them back."""
    from fullprint.service import Service
    svc = Service(tmp_path)
    state = {"grid": {"cols": 3, "rows": 2, "points": _pts([0, 0.3, 0.5, 1], [0, 0.5, 1]), "saved": True,
                      "us": [0, 0.3, 0.5, 1], "vs": None}}
    svc.print_grid = lambda tid, piece, *a: dict(state["grid"])
    svc.set_print_grid = lambda tid, piece, body: state.update(grid={**body, "saved": True})
    svc.publish = lambda *a, **k: None
    svc._grid_history = lambda tid, piece: tmp_path / f"hist-{piece}.json"
    svc.grid_check = lambda tid, piece: {}
    svc._grid_save("t", "F", 2, 2, _pts([0, 0.5, 1], [0, 0.5, 1]), "x")
    assert state["grid"]["us"] is None and state["grid"]["cols"] == 2
    svc.grid_undo("t", "F")
    assert state["grid"]["us"] == [0, 0.3, 0.5, 1] and state["grid"]["cols"] == 3
