import numpy as np

from fullprint import gridref, printfile

SPEC = {"kind": "sweat", "canvas": [12000, 6000], "pieces": {
    "front": {"box": [2636, 1880, 3336, 3952], "outline": [3249, 2396, 2109, 2955], "body": [3249, 2396, 2109, 2636],
              "band": [3249, 5032, 2109, 319], "collar": [3764, 1975, 1077, 157], "polygon": [[3249, 2396], [5358, 2396], [5358, 5351], [3249, 5351]]},
    "lsleeve": {"box": [9400, 2416, 2552, 3416], "outline": [9752, 3176, 1837, 2175], "body": [9752, 3176, 1837, 1855],
                "band": [9752, 5031, 1837, 320], "collar": None, "polygon": [[9752, 3176], [11589, 3176], [11589, 5351], [9752, 5351]]},
}}


def test_label_point_is_the_numbered_square_centre():
    c = printfile.NUMBER_CELL
    assert gridref.label_point(SPEC, "F1", "F") == (2636 + c / 2, 1880 + c / 2)
    # 12 squares a row (3336 / 300 -> 12): F13 starts row 2, F54 = row 5 (index 4), col 6 (index 5)
    assert gridref.label_point(SPEC, "F13", "F") == (2636 + c / 2, 1880 + 1.5 * c)
    assert gridref.label_point(SPEC, "f54", "F") == (2636 + 5.5 * c, 1880 + 4.5 * c)
    x, y = gridref.label_point(SPEC, "F12", "F")  # the last square of a row is cut by the box: centred in what is left
    assert x == (2636 + 11 * c + 2636 + 3336) / 2
    assert gridref.label_point(SPEC, "BO2", "cuffL") == (9752 + 1.5 * c, 5031 + c / 2)  # 320 px: 2 rows, BO2 in row 1
    assert gridref.label_point(SPEC, "BO2", "hem") == (3249 + 1.5 * c, 5032 + c / 2)
    assert gridref.label_point(SPEC, "C1", "collar") == (3764 + c / 2, 1975 + 157 / 2)
    assert gridref.label_point(SPEC, "X9", "F") is None and gridref.label_point(SPEC, "F999", "F") is None


def test_fit_moves_the_grid_onto_the_labels_and_drops_an_outlier():
    crop = SPEC["pieces"]["front"]["body"]
    cols, rows = 6, 8
    s, t = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
    pts = np.stack([100 + s.ravel() * 400, 50 + t.ravel() * 500], 1)  # crop -> photo: x 100..500, y 50..550
    labels = []
    for name, _, _ in [lb for lb in gridref.piece_labels(SPEC, "F", crop)]:
        X, Y = gridref.label_point(SPEC, name, "F")
        st = np.array([[(X - crop[0]) / crop[2], (Y - crop[1]) / crop[3]]])
        x, y = gridref.lattice_eval(pts, cols, rows, st)[0]
        labels.append({"label": name, "x": x + 12, "y": y - 6})  # the reference shows everything 12 px right, 6 up
    labels[10]["x"] += 80  # a misread label
    r = gridref.fit(pts, cols, rows, crop, SPEC, "F", labels, dense=(24, 24), local=False)
    assert (r["cols"], r["rows"]) == (24, 24) and len(r["points"]) == 25 * 25
    assert [d["label"] for d in r["dropped"]] == [labels[10]["label"]]
    assert max(u["left_px"] for u in r["used"]) < 3
    mid = gridref.lattice_eval(r["points"], 24, 24, np.array([[0.5, 0.5]]))[0]
    assert np.allclose(mid, [300 + 12, 300 - 6], atol=2)


def test_fit_local_leaves_out_the_overall_shift_and_keeps_a_bend():
    crop = SPEC["pieces"]["front"]["body"]
    cols, rows = 6, 8
    s, t = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
    pts = np.stack([100 + s.ravel() * 400, 50 + t.ravel() * 500], 1)
    labels = []
    for name, _, _ in gridref.piece_labels(SPEC, "F", crop):
        X, Y = gridref.label_point(SPEC, name, "F")
        st = np.array([[(X - crop[0]) / crop[2], (Y - crop[1]) / crop[3]]])
        x, y = gridref.lattice_eval(pts, cols, rows, st)[0]
        bump = 10 if name == "F66" else 0  # one fold pulls F66 down 10 px; all shifted 12 px right
        labels.append({"label": name, "x": x + 12, "y": y + bump})
    r = gridref.fit(pts, cols, rows, crop, SPEC, "F", labels, dense=(24, 24))
    assert abs(r["trend_left_out_px"] - 12) < 3
    X, Y = gridref.label_point(SPEC, "F66", "F")
    st = np.array([[(X - crop[0]) / crop[2], (Y - crop[1]) / crop[3]]])
    before, after = gridref.lattice_eval(pts, cols, rows, st)[0], gridref.lattice_eval(r["points"], 24, 24, st)[0]
    assert abs(after[0] - before[0]) < 2 and 4 < after[1] - before[1] < 11


def test_prompt_adds_the_photo_notes_after_the_rules():
    base = gridref.prompt(SPEC, ["F", "L"])
    assert base == gridref.base_prompt(SPEC, ["F", "L"]) and "About this photo" not in base
    p = gridref.prompt(SPEC, ["F", "L"], "  The left arm hangs at the side.  ")
    assert p.startswith(base) and p.endswith("The left arm hangs at the side.")
    assert gridref.prompt(SPEC, ["F"], "   ") == gridref.prompt(SPEC, ["F"])


def test_sleeve_spans_follow_the_turn_and_cuffs_their_sleeve():
    assert printfile.visible_span("L") == (0.0, 0.5) and printfile.visible_span("R") == (0.5, 1.0)
    assert printfile.sleeve_span("L", 1) == (0.25, 0.75) == printfile.sleeve_span("R", 1)
    assert printfile.sleeve_span("L", 2) == (0.5, 1.0) and printfile.sleeve_span("R", 2) == (0.0, 0.5)
    assert printfile.span(0.5) == (0.25, 0.75) and printfile.visible_span("F") == (0.0, 1.0)

    class L:
        def __init__(self, piece, vs=None):
            self.piece, self.visibleSpan = piece, vs
    layers = [L("L", (0.1, 0.6)), L("cuffL"), L("cuffR")]
    assert printfile.visible_span("cuffL", layers[1], layers) == (0.1, 0.6)
    assert printfile.visible_span("cuffR", layers[2], layers) == (0.5, 1.0)


def test_prompt_carries_the_lessons_before_the_photo_notes():
    p = gridref.prompt(SPEC, ["F"], "Arm bent.", ["No dashed lines."])
    assert p.index("No dashed lines.") < p.index("Arm bent.") and "- No dashed lines." in p


def test_scores():
    from fullprint import checks
    assert checks.score_grid({"coverage": 1, "folds": 0, "seam_to_edge_px": {"median": 2}, "stretch": 2, "ok": True,
                              "issues": []}) == {"score": 100, "ok": True, "issues": []}
    bad = checks.score_grid({"coverage": 0.97, "folds": 2, "seam_to_edge_px": {"median": 8}, "stretch": 2, "ok": False,
                             "issues": ["x"]})
    torn = checks.score_grid({"coverage": 1, "folds": 30, "seam_to_edge_px": {"median": 2}, "stretch": 9, "issues": [],
                              "print": {"piece_px": 10000, "flip_px": 50, "tear_px": 50}})
    assert torn["score"] == 70 and not torn["ok"] and len(torn["issues"]) == 2
    assert bad["score"] < checks.PASS and not bad["ok"]
    sp = checks.score_split({"flagged_px": 609, "by_kind": {"off_edge": 502}, "top": []}, 793650)
    assert 85 <= sp["score"] <= 95 and sp["issues"][0].endswith("502 px")


def test_fit_takes_labels_on_one_row_of_a_band():
    crop = SPEC["pieces"]["front"]["band"]
    cols, rows = 8, 2
    s, t = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
    pts = np.stack([100 + s.ravel() * 700, 500 + t.ravel() * 60], 1)
    labels = []
    for n in range(1, 8):
        X, Y = gridref.label_point(SPEC, f"BO{n}", "hem")
        st = np.array([[(X - crop[0]) / crop[2], (Y - crop[1]) / crop[3]]])
        x, y = gridref.lattice_eval(pts, cols, rows, st)[0]
        labels.append({"label": f"BO{n}", "x": x, "y": y + (4 if n == 4 else 0)})
    r = gridref.fit(pts, cols, rows, crop, SPEC, "hem", labels, dense=(48, 6))
    assert len(r["points"]) == 49 * 7


def test_print_field_finds_a_mirrored_band():
    from fullprint import checks
    g = 32
    s, t = np.meshgrid(np.linspace(0, 1, g), np.linspace(0, 1, g))
    m = np.stack([s, t], -1).astype(np.float32)
    h = w = 200
    yy, xx = np.mgrid[0:h, 0:w] / (h - 1)
    uv = np.stack([xx, yy], -1).astype(np.float32)
    on = np.ones((h, w), bool)
    assert checks.print_field(m, uv, on)["flip_px"] == 0
    m2 = m.copy()
    m2[:, 12:20, 0] = m[:, 12:20, 0][:, ::-1]  # a mirrored strip
    assert checks.print_field(m2, uv, on)["flip_px"] > 500


def test_score_counts_the_worst_side():
    from fullprint import checks
    base = {"coverage": 1, "folds": 0, "seam_to_edge_px": {"median": 2}, "stretch": 2, "issues": [],
            "print": {"piece_px": 10000, "flip_px": 0, "tear_px": 0}}
    assert checks.score_grid(base)["score"] == 100
    off = checks.score_grid({**base, "sides": {"top": {"median_px": 64}, "left": {"median_px": 2}}})
    assert off["score"] == 60 and "top" in off["issues"][0]


def test_print_defects_finds_a_mirrored_strip_and_clusters_it():
    from fullprint import checks
    g = 48
    s = np.linspace(0, 1, g)
    m = np.stack(np.meshgrid(s * 100, s * 100), -1).astype(np.float32)
    m[:, 20:28, 0] = m[:, 20:28, 0][:, ::-1]  # a strip turned over
    h = w = 200
    yy, xx = np.mgrid[0:h, 0:w] / (h - 1)
    uv = np.stack([xx, yy], -1).astype(np.float32)
    d = checks.print_defects(m, uv, np.ones((h, w), bool))
    assert d["flip"].sum() > 100 and d["flip"][:, :60].sum() == 0
    spots = checks.defect_clusters(d)
    assert spots and spots[0]["n"] == 1 and spots[0]["flip_px"] > 100
    assert 70 <= spots[0]["box"][0] and spots[0]["box"][2] <= 125


def test_grid_ops_set_and_edge_smooth_and_unknown_keys():
    import pytest
    from fullprint import checks, printfile
    P = printfile.grid_st(2, 2) * 100
    Q, rep = checks.grid_ops(P, 2, 2, [{"op": "set", "nodes": [[1, 2, 40, 120]]}])
    assert np.allclose(Q[2 * 3 + 1], [40, 120]) and rep[0]["nodes"] == 1
    Q2, _ = checks.grid_ops(Q, 2, 2, [{"op": "smooth", "edges": True, "strength": 1.0}])
    assert np.allclose(Q2[2 * 3 + 1], [50, 100])  # back between its border neighbours
    assert np.allclose(Q2[2 * 3], Q[2 * 3])  # a corner stays
    with pytest.raises(ValueError):
        checks.grid_ops(P, 2, 2, [{"op": "snap", "max": 40}])


def test_flow_diff_measures_a_shift():
    import numpy as np
    from fullprint import gridref
    rng = np.random.default_rng(0)
    base = (rng.random((200, 200, 3)) * 255).astype(np.uint8)
    import cv2
    base = cv2.GaussianBlur(base, (5, 5), 0)
    ref = np.roll(base, 4, axis=1)  # everything 4 px to the right
    m = np.zeros((200, 200), bool)
    m[40:160, 40:160] = True
    _flow, st = gridref.flow_diff(base, ref, {"F": m})
    assert abs(st["F"]["shift"][0] - 4) < 1.0 and abs(st["F"]["shift"][1]) < 1.0
