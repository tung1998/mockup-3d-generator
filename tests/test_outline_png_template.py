"""A print template given as a flat PNG (the cap's "size area.png"): opaque shapes with a green seam line, notes
inside. import_outline_png turns it upright and splits it into pieces left to right."""
import json

import cv2
import numpy as np
from PIL import Image

from fullprint import printfile


def test_cap_png_splits_into_three_upright_pieces(tmp_path):
    # the printer's layout: three shapes stacked top to bottom (a quarter turn from upright)
    a = np.zeros((300, 100, 4), np.uint8)
    for y0, y1 in ((10, 90), (110, 190), (210, 290)):
        a[y0:y1, 10:90] = (255, 255, 255, 255)
        cv2.rectangle(a, (10, y0), (89, y1 - 1), (60, 200, 60, 255), 1)
    a[40:50, 40:60] = (60, 200, 60, 255)  # a green note inside ("up"): no seam
    png = tmp_path / "size area.png"
    Image.fromarray(a, "RGBA").save(png)
    spec = printfile.import_outline_png(png, tmp_path, "cap")
    k = printfile.OUTLINE_KINDS["cap"]["scale"]
    assert spec["canvas"] == [300 * k, 100 * k]
    assert list(spec["pieces"]) == ["brimunder", "brim", "crown"]
    xs = [p["box"][0] for p in spec["pieces"].values()]
    assert xs == sorted(xs)
    d = tmp_path / "print-templates" / "cap"
    assert json.loads((d / "spec.json").read_text())["kind"] == "cap"
    seams = np.asarray(Image.open(d / "seams.png"))[..., 3] > 0
    # the note inside the first shape (canvas px ~ (45 x k, 50 x k) turned) carries no seam
    assert seams.any() and not seams[seams.shape[0] // 2, seams.shape[1] // 6]
    assert printfile.numbered_design(d, spec).is_file()


def test_cap_pieces_map_to_the_cap_template():
    from fullprint.layers import NAMES, PAINT_PROMPTS, PALETTE, classify
    assert printfile.guess_kind(["crown", "brim"]) == "cap"
    assert printfile.guess_kind(["F", "L", "R", "collar"]) == "tee"
    # the garment panels keep their codes (saved labels.png), the cap's come after
    assert NAMES[:9] == ["F", "B", "L", "R", "collar", "cuff", "hem", "hood", "pocket"]
    for k in printfile.CAP_PIECES:
        px = np.array([[PALETTE[k][3]]], np.uint8)
        assert classify(px)[0, 0] == NAMES.index(k) + 1
        assert printfile.FIT_PART[k] == k and k in printfile.OUTLINE_PIECES
    assert "cap" in PAINT_PROMPTS
    spec = {"pieces": {k: {"outline": [10 * i, 0, 10, 10]} for i, k in enumerate(printfile.CAP_PIECES)}}
    assert set(printfile.crops(spec, list(printfile.CAP_PIECES))) == set(printfile.CAP_PIECES)


def test_cap_piece_codes_are_valid():
    # step 2 of a cap failed: the piece check (template.CODES) knew only garment codes
    from fullprint.layers import PALETTE
    from fullprint.template import CODES
    for name in ("crown", "brim", "brimunder"):
        assert name in CODES and name in PALETTE


V_CROWN = [[0, 1000], [0, 300], [300, 0], [420, 0], [500, 400], [580, 0], [700, 0], [1000, 300], [1000, 1000]]


def test_cap_dart_is_found_and_sewn_shut():
    # a trucker cap's front has a V dart cut down from the top: sewn shut on the cap, the fit and the checks laid the
    # V's sides on the dome's edge (cap01front / cap02q34 crown 75 / 57, 13-21 px "top side" off, print squeezed)
    import numpy as np
    from fullprint import printfile
    d = printfile.dart_of(V_CROWN)
    assert d is not None and list(d["apex"]) == [500, 400]
    assert sorted(map(tuple, (d["a"], d["b"]))) == [(420, 0), (580, 0)]
    assert len(d["sides"]) == 2
    a, b = printfile.dart_close(np.array([d["a"], d["b"]], float), d)
    assert np.hypot(*(a - b)) < 1.0  # the two tips meet
    pts = np.array([[100, 900], [900, 900], [200, 300], [800, 500], [500, 900]], float)
    back = printfile.dart_close(printfile.dart_close(pts, d), d, inverse=True)
    assert np.allclose(back, pts, atol=1e-6)
    # a shirt's neckline is shallow: no dart
    assert printfile.dart_of([[0, 1000], [0, 0], [350, 0], [500, 120], [650, 0], [1000, 0], [1000, 1000]]) is None


def test_dart_sides_are_not_measured_as_outline():
    import numpy as np
    from fullprint import checks, printfile
    d = printfile.dart_of((np.asarray(V_CROWN, float) / 1000).tolist())
    line = np.array([[0.46, 0.2], [0.54, 0.2], [0.0, 0.5], [0.36, 0.0]])
    assert checks._off_dart(line, d).tolist() == [False, False, True, True]
    # the lattice is laid on the template sewn shut (printfile.lattice_open): no node lands in the notch any more
    # (they fell onto the centre seam and the editor drew a grey wedge round the apex)
    m = checks.dart_nodes(d, 10, 10)
    assert not m.any()
    st = printfile.lattice_open(printfile.grid_st(10, 10), d)
    back = printfile.lattice_open(st, d, inverse=False)
    assert np.allclose(back, printfile.grid_st(10, 10), atol=1e-6)


def test_brim_underside_is_not_dark_wall():
    # cap01front: the brim's underside, dark grey in its own shadow over a charcoal backdrop, was flagged wall_in
    # (13k px) and peeled by every labels_apply
    import numpy as np
    from fullprint import pixels
    from fullprint.layers import NAMES
    h, w = 120, 160
    photo = np.full((h, w, 3), 40, np.uint8)  # charcoal backdrop
    lab = np.zeros((h, w), np.uint8)
    lab[20:60, 20:140] = NAMES.index("brim") + 1
    photo[20:60, 20:140] = 235
    lab[60:100, 20:140] = NAMES.index("brimunder") + 1
    photo[60:100, 20:140] = 46  # the underside in shadow
    assert not pixels.dark_wall_in(lab, photo)[60:100].any()
    lab2 = lab.copy()
    lab2[60:100, 20:140] = NAMES.index("brim") + 1  # the same dark px as an ordinary piece: peeled as wall
    assert pixels.dark_wall_in(lab2, photo)[60:100].sum() > 500


U_BRIM = [[0, 0], [0, 600], [100, 900], [500, 1000], [900, 900], [1000, 600], [1000, 0], [900, 0], [700, 300],
          [500, 400], [300, 300], [100, 0]]


def test_only_the_crown_closes_a_dart():
    # the brim's U notch is its inner edge sewn onto the crown: closed like a dart, the brim's middle tore (cap01..04
    # brim 79-86, a stretched strip down its centre)
    from fullprint import printfile
    assert printfile.dart_of(U_BRIM) is not None  # a deep notch from the top all the same
    assert printfile.DART_PIECES == ("crown",)
    import inspect
    src = inspect.getsource(printfile.harmonic_fit)
    assert "DART_PIECES" in src and "dart=_base(piece) in CAP_PIECES" not in src


def test_dart_snap_keeps_points_out_of_the_notch():
    # the person ("chỗ đường nối chỉ còn lỗi nhiều"): the render showed the notch's print (a strip, the V's cut lines)
    # on the cap's centre seam; a print point in the notch goes just inside the fabric beside its nearer side
    from fullprint import printfile
    d = printfile.dart_of(V_CROWN)
    A, s, g = printfile._dart_angles(d)
    inside = np.array([[500, 100], [470, 50], [530, 50], [500, 300]], float)
    out = printfile.dart_snap(inside, d)
    w = (np.arctan2(out[:, 1] - A[1], out[:, 0] - A[0]) - s) % (2 * np.pi)
    assert ((w > g) & (w < 2 * np.pi)).all()  # none left in the notch
    up = (np.asarray(d["a"], float) + np.asarray(d["b"], float)) / 2 - A
    C = A - printfile.DART_TIP * up / np.hypot(*up)  # turned round a point below the apex (the cut line's tip)
    assert np.allclose(np.hypot(*(out - C).T), np.hypot(*(inside - C).T))  # radius kept
    far = np.array([[100, 900], [900, 500]], float)
    assert np.allclose(printfile.dart_snap(far, d), far)  # the fabric itself untouched


def test_crown_is_laid_as_a_dome():
    # the person ("không tạo được hiệu ứng mặt cầu"): a flat Tutte map spread the template's columns evenly over the
    # crown; lifted onto a dome, the side columns (seen at a slant) are narrower than the middle ones
    from fullprint import printfile
    xs, ys = np.meshgrid(np.linspace(0, 400, 21), np.linspace(0, 200, 11))
    P = np.c_[xs.ravel(), ys.ravel()]
    Z = printfile.dome_xyz(P, printfile.DOME_DEPTH)
    assert Z.shape == (len(P), 3)
    row = Z[5 * 21:6 * 21, 2]
    assert row[10] > row[1] >= row[0]  # highest in the middle
    seg = np.linalg.norm(np.diff(Z[5 * 21:6 * 21], axis=0), axis=1)
    assert seg[0] > seg[9] * 1.05  # a step at the side runs further over the dome than one in the middle


def test_numbered_squares_keep_each_piece_inside_its_outline(tmp_path):
    # the cap's crown box reaches over the brim's right tip: the numbered design printed crown squares (CR1, CR10...)
    # on the brim's tip, so the brim looked fitted onto the wrong piece
    from PIL import Image
    from fullprint import printfile
    spec = {"canvas": [2000, 1000], "pieces": {
        "brim": {"box": [0, 0, 1000, 1000], "polygon": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]},
        "crown": {"box": [900, 0, 1100, 1000], "polygon": [[1000, 0], [2000, 0], [2000, 1000], [1000, 1000]]}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    f = printfile.numbered_design(tmp_path, spec)
    im = np.asarray(Image.open(f).convert("RGB"), int)
    brim_tints = [np.array(t) for t in printfile.NUMBER_TINTS.get("brim", printfile.NUMBER_TINTS["front"])]
    px = im[250, 475]  # canvas (950, 500): inside the brim, under the crown's box
    assert min(np.abs(px - t).sum() for t in brim_tints) < 30


def _fit_flips(T, mesh):
    tris, P = mesh.tris(), mesh.verts()
    tu, tv = T[tris[:, 1]] - T[tris[:, 0]], T[tris[:, 2]] - T[tris[:, 0]]
    pu, pv = P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]]
    r = (tu[:, 0] * tv[:, 1] - tu[:, 1] * tv[:, 0]) / (pu[:, 0] * pv[:, 1] - pu[:, 1] * pv[:, 0])
    return int((r * np.sign(np.median(r)) <= 0).sum())


def test_brim_is_fitted_through_a_square_without_ripples():
    # the person ("rất xấu, rất lỗi"): a Tutte map straight onto the brim's U outline rippled the stripes and folded
    # at the tips; both outlines laid on one square first and matched through it fold nowhere
    from fullprint import printfile
    from fullprint.geometry import build_mesh
    photo = [[100, 100], [600, 80], [1100, 100], [1080, 300], [850, 420], [600, 450], [350, 420], [120, 300]]
    mesh = build_mesh(photo, 30, 1.0)
    box = (0, 0, 1000, 1000)
    T = printfile.outline_harmonic_fit(U_BRIM, box, mesh, square=True)
    assert T is not None and _fit_flips(T, mesh) == 0
    assert "brim" in printfile.SQUARE_PIECES and "brimunder" in printfile.SQUARE_PIECES
    # the photo's middle of the top edge lands on the bottom of the U (the inner edge, sewn on the crown)
    P = mesh.verts()
    k = int(np.argmin(np.hypot(P[:, 0] - 600, P[:, 1] - 80)))
    assert abs(T[k][0] - 500) < 60 and abs(T[k][1] - 400) < 60


def test_dart_close_leaves_the_fabric_below_the_apex():
    # sewing a dart only gathers the fabric above its apex: the old angular closing bowed a row 800 px below the
    # apex by 150 px (stripes arched over the whole crown)
    from fullprint import printfile
    d = printfile.dart_of(V_CROWN)
    below = np.array([[100, 900], [300, 600], [700, 450], [900, 990]], float)
    assert np.allclose(printfile.dart_close(below, d), below)
    above = np.array([[200, 100], [800, 300]], float)
    out = printfile.dart_close(above, d)
    assert np.allclose(out[:, 1], above[:, 1])  # a row stays a row


def test_simple_loop_cuts_a_flap_joined_at_one_vertex():
    # cap02q34's brim tip: the boundary passed vertex 15 twice (a flap of 3 vertices); pinned onto the template's
    # outline the flap folded over the brim's edge (735 px turned over)
    from fullprint.printfile import _simple_loop
    loop = np.array([1, 2, 15, 7, 8, 9, 15, 11, 12, 13])
    assert _simple_loop(loop).tolist() == [1, 2, 15, 11, 12, 13]
    assert _simple_loop(np.arange(6)).tolist() == list(range(6))


def test_brim_is_laid_on_a_cylinder_so_its_sides_are_foreshortened():
    # cap04man (the person: "trông có chán đời không"): the brim's squares spread evenly along the visible rim and its
    # rows waved; on a cylinder bent round the head the sides count for more length (squeezed in the photo)
    from fullprint.printfile import brim_xyz
    P = np.array([[0.0, 0.0], [500.0, 0.0], [1000.0, 0.0]])
    X = brim_xyz(P)
    assert X[1, 2] > X[0, 2] and X[1, 2] > X[2, 2]
    # equal photo steps near the side are longer on the cylinder than near the middle
    Q = brim_xyz(np.array([[0.0, 0], [50, 0], [475, 0], [525, 0], [1000, 0]]))
    side, mid = np.linalg.norm(Q[1] - Q[0]), np.linalg.norm(Q[3] - Q[2])
    assert side > mid * 1.3
