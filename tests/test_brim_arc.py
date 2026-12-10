"""A cap brim as a rigid bent plate (printfile.brim_project), posed onto the photo piece: its front view has straight
columns narrowing to the sides and rows one curve shifted down - the person's own hand-tuned brim (cap10table,
2026-12-09) - and a turned cap is the same plate turned ("cơ bản là nó cứng")."""
import numpy as np
import cv2

from fullprint import printfile

BOX = (1000, 100, 2000, 1500)
FRONT = np.array([0.5, 0.0, -0.5, 0.0, 0.5, 650, 250, 0.0])  # rho, yaw, pitch, roll, scale, x, y, perspective


def _outline():
    s, t = np.linspace(0, 1, 60), np.linspace(0, 1, 30)
    U = np.r_[s, np.ones(30), s[::-1], np.zeros(30)]
    V = np.r_[0.2 + 0.25 * (2 * s - 1) ** 2, t, 1 - 0 * s, t[::-1]]
    return U, V


def _scene(p):
    bx, by, bw, bh = BOX
    U, V = _outline()
    lab = np.zeros((900, 1300), np.uint8)
    cv2.fillPoly(lab, [np.rint(printfile.brim_project(p, U, V, bw, bh)).astype(np.int32)], 7)
    return np.c_[bx + U * bw, by + V * bh], lab


def test_a_front_plate_has_columns_narrowing_to_the_sides_and_parallel_rows():
    g = printfile.grid_st(10, 8)
    n = printfile.brim_project(FRONT, g[:, 0], g[:, 1], BOX[2], BOX[3]).reshape(9, 11, 2)
    steps = np.diff(n[4, :, 0])
    assert steps[5] > steps[0] and abs(steps[0] - steps[-1]) < 1e-6
    d = n[1:, :, 1] - n[:-1, :, 1]
    assert np.ptp(d) < 0.05 * d.mean()  # every row the same curve, shifted


def test_a_front_brim_is_posed_and_its_inverse_agrees():
    poly, lab = _scene(FRONT)
    got = printfile.arc_params(poly, BOX, lab, 7)
    assert got is not None and got[1] > 0.95 and printfile._arc_ok(got)
    g = printfile.grid_st(10, 8)
    q = got[0].fwd(g[:, 0], g[:, 1])
    assert np.median(np.abs(got[0].inv(q) - g)) < 0.01
    nodes = q.reshape(9, 11, 2)
    assert (np.diff(nodes[..., 0], axis=1) > 0).all() and (np.diff(nodes[..., 1], axis=0) > 0).all()  # no fold


def test_a_poor_fit_or_a_cap_turned_far_keeps_the_other_fit():
    w = printfile._ArcWarp(lambda u, v: u)
    w.p = FRONT.copy()
    assert printfile._arc_ok((w, 0.96)) and not printfile._arc_ok((w, 0.9))
    w.p = FRONT.copy(); w.p[1] = 0.9  # a 3/4 / profile view
    assert not printfile._arc_ok((w, 0.96))


def test_a_stiff_cap_piece_is_judged_by_its_own_size():
    from fullprint import checks
    c = {"coverage": 0.9997, "seam_to_edge_px": {"median": 4.2, "p90": 10.0}, "folds": 0,
         "sides": {"bottom": {"median_px": 6.0}, "run": {"median_px": 12.0, "worst_at": [185, 829]}},
         "issues": ["đường may (seam) lệch mép mảnh 4.2 px (trung vị; cạnh lệch nhất: run)",
                    "đoạn đường may lệch mép 12 px liền quanh [185, 829] (sides.run)"],
         "print": {"piece_px": 244092, "flip_px": 0, "tear_px": 0, "squeezed_px": 0, "stretched_px": 0}}
    assert not checks.score_grid(c)["ok"]  # a garment piece: 12 px off over a run fails (the cap10table brim: 75)
    v = checks.score_grid({**c, "seam_tol": 11.2})  # a ~930 px brim
    assert v["ok"] and v["score"] >= 95 and not v["issues"]
