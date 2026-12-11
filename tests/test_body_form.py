"""A torso seen front / back is a cylinder: the template's columns narrow toward both sides (the person, 2026-12-10,
from their own step-3 grids: gen0040 F 25 px cells in the middle, 5-10 px at the sides). The machine's flat fit spread
them evenly and every seam check passed; `col_form` fails such a grid, and the body fit solves its inside on the torso
unwrapped round a cylinder (printfile.BODY_CYL), the seams still pinned on the edge."""
import cv2
import numpy as np

from fullprint import checks, printfile
from fullprint.geometry import build_mesh
from fullprint.layers import NAMES

# the tee template's front piece (print-templates/tee/spec.json), as in test_body_covered_corner
BOX = (2636, 1880, 3336, 3952)
POLY = np.array([
    [3453, 2575], [3498, 2993], [3470, 3257], [3414, 3444], [3415, 5012], [4057, 5032], [5191, 5015],
    [5190, 3423], [5129, 3206], [5108, 2942], [5145, 2570], [4650, 2468], [4642, 2580], [4567, 2737],
    [4491, 2803], [4322, 2853], [4149, 2822], [4065, 2765], [3972, 2619], [3950, 2468]], np.float64)
K, OFF = 0.25, np.array([-750.0, -550.0])  # template px -> photo px


def _code(k):
    return NAMES.index(k) + 1


def _front():
    P = POLY * K + OFF
    lab = np.zeros((900, 700), np.int32)
    ip = lambda a: np.rint(a).astype(np.int32)  # noqa: E731
    cv2.fillPoly(lab, [ip(P)], _code("F"))
    cv2.polylines(lab, [ip(P[11:20])], False, _code("collar"), 14)
    for a, b, k in ((0, 4, "R"), (7, 11, "L")):
        side = P[a:b] + (np.array([-14.0, 0.0]) if k == "R" else np.array([14.0, 0.0]))
        cv2.polylines(lab, [ip(side)], False, _code(k), 14)
    cv2.polylines(lab, [ip(P[4:7] + [0, 8])], False, _code("hem"), 12)
    f = (lab == _code("F")).astype(np.uint8)
    cs, _ = cv2.findContours(f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return lab, max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)


def _lattice(xs_of_u, cols=20, rows=24):
    u = np.linspace(-1, 1, cols + 1)
    ys = np.linspace(40, 520, rows + 1)
    xs = xs_of_u(u)
    return np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2), cols, rows


def _mask():
    m = np.zeros((560, 420), bool)
    m[35:526, 55:366] = True
    return m


def test_even_columns_fail_and_a_cylinder_passes():
    flat, c, r = _lattice(lambda u: 210 + 150 * u)
    cyl, _, _ = _lattice(lambda u: 210 + 150 * np.sin(u * 1.3) / np.sin(1.3))
    f, k = checks.col_form(flat, c, r, _mask()), checks.col_form(cyl, c, r, _mask())
    assert f and f["ratio"] > checks.COL_FORM_FAIL
    assert k and k["ratio"] < checks.COL_FORM_FAIL
    base = {"cols": c, "rows": r, "coverage": 1.0, "folds": 0, "seam_to_edge_px": {"median": 1, "p90": 1},
            "sides": {}, "print": {"piece_px": 50000}}
    assert not checks.score_grid({**base, "col_form": f})["ok"]
    assert checks.score_grid({**base, "col_form": k})["ok"]


def test_the_body_fit_narrows_the_side_columns():
    lab, outline = _front()
    mesh = build_mesh(outline, 20, 1.0)
    mask = lab == _code("F")
    g = printfile.harmonic_grid([tuple(p) for p in POLY], list(BOX), mesh, "F", 30, 38, labels=lab)
    assert g is not None
    cf = checks.col_form(g, 30, 38, mask)
    # the flat fit (BODY_CYL None, the code before): ~1.0; the cylinder's ~0.6
    assert cf and cf["ratio"] < checks.COL_FORM_FAIL
    lattice = checks.grid_check(g, 30, 38, mask, None, None)
    assert lattice["folds"] == 0 and lattice["coverage"] >= 0.99


def test_col_form_reads_the_saved_spacing_and_skips_a_gap():
    """Kiểm duyệt 2026-12-11: a saved grid with its own column fractions (`us`) was judged as if even, and a pocket
    cutting a row joined cells that are not neighbours."""
    c, r = 20, 24
    u = np.linspace(0, 1, c + 1) ** 1.0
    us = (np.sin((u * 2 - 1) * 1.3) / np.sin(1.3) + 1) / 2  # columns narrow toward the sides in the template ...
    xs = 55 + 311 * us  # ... and the photo's cells follow them: the form is right
    ys = np.linspace(40, 520, r + 1)
    pts = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    even = checks.col_form(pts, c, r, _mask())
    assert even and even["ratio"] < checks.COL_FORM_FAIL  # (cells narrow on the photo = narrow on the template here)
    with printfile.grid_spacing(list(us), None):
        spaced = checks.col_form(pts, c, r, _mask())
    assert spaced and spaced["ratio"] > checks.COL_FORM_FAIL  # a flat print: the cells match the template's widths


def test_col_form_a_pocket_hole_does_not_make_a_middle_cell_a_side():
    """Kiểm duyệt 2026-12-11b/c: a hole across a row (a pocket, a cord) cut the row into runs and the longest run's ends
    were taken for the body's sides: a middle cell counted as a side, or (two holes) too few cells to measure at all.
    The sides are the ends of the row's own on-piece extent. Two holes leave only 2 cells a side: the longest-run
    version returned None here (and ~0.8 with one hole), this one measures the cylinder."""
    c, r = 20, 24
    cyl, _, _ = _lattice(lambda u: 210 + 150 * np.sin(u * 1.3) / np.sin(1.3))
    m = _mask()
    for a, b in ((80, 150), (270, 340)):
        m[150:480, a:b] = False
    got = checks.col_form(cyl, c, r, m)
    assert got and got["ratio"] < 0.6, got  # the cylinder's real 0.4: sides read from the outer cells
    flat, _, _ = _lattice(lambda t: 210 + 150 * t)
    got = checks.col_form(flat, c, r, m)
    assert got and got["ratio"] > checks.COL_FORM_FAIL, got


def test_no_unwrap_without_an_armpit_below_the_neck():
    """Kiểm duyệt 2026-12-11: with no armpit under the neck the ramp was None and the whole torso, shoulders too, was
    unwrapped; now nothing is."""
    box = np.array([[0, 0], [300, 0], [300, 400], [0, 400]], float)
    P = np.array([[20.0, 50.0], [280.0, 300.0], [150.0, 200.0]])
    flat = {"neckL": (120, 100), "neckR": (180, 100), "armpitL": (10, 98), "armpitR": (290, 99)}
    assert np.allclose(printfile._form_photo(P, box, flat), P)
    ok = {"neckL": (120, 20), "neckR": (180, 20), "armpitL": (10, 120), "armpitR": (290, 120)}
    got = printfile._form_photo(P, box, ok)
    assert abs(got[1, 0] - P[1, 0]) > 5 and abs(got[0, 0] - P[0, 0]) < 1e-6  # below the ramp moved, above it not


def test_row_even_reads_the_saved_row_spacing():
    """Kiểm duyệt 2026-12-11: rows the person made taller on purpose (a saved grid's `vs`) read as uneven."""
    c, r = 20, 24
    vs = np.concatenate([np.linspace(0, 0.7, 15), np.linspace(0.7, 1, 11)[1:]])  # 14 tall rows, then 10 short ones
    xs = np.linspace(60, 360, c + 1)
    ys = 40 + 480 * vs
    pts = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    m = _mask()
    plain = checks.row_even(pts, c, r, m)
    with printfile.grid_spacing(None, list(vs)):
        spaced = checks.row_even(pts, c, r, m)
    assert plain and plain["ratio"] > checks.ROW_EVEN_FAIL
    assert spaced and spaced["ratio"] < 1.1
