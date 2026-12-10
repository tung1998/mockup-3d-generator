"""One squeezed / stretched print spot packed in one place fails the piece, though the 2% bar (spread over the
whole piece) lets it pass: gen0024 F (print crushed under a hand, 2.7k px = 0.6%) and gen0018 B (a row smeared
under the hood, 15.9k px = 3%) scored 96-98."""
import numpy as np

from fullprint import checks


def _grid(spot: int, n: int = 460000) -> dict:
    return {"coverage": 1.0, "folds": 0, "seam_to_edge_px": {"median": 1, "p90": 4}, "stretch": 2, "issues": [],
            "sides": {}, "print": {"piece_px": n, "flip_px": 0, "tear_px": 0, "squeezed_px": spot,
                                   "stretched_px": 0, "warp_spot_px": spot}}


def test_warp_spot_counts_the_largest_cluster():
    m = np.zeros((300, 300), bool)
    m[10:60, 10:60] = True  # 2500 px in one spot
    m[200:205, 200:205] = True  # a small one far away
    assert checks.warp_spot(m) == 2500
    assert checks.warp_spot(np.zeros((5, 5), bool)) == 0


def test_a_packed_squeeze_fails_the_piece():
    v = checks.score_grid(_grid(2700))
    assert not v["ok"]
    assert any("warp_spot" in i for i in v["issues"])


def test_small_spots_still_pass():
    assert checks.score_grid(_grid(731))["ok"]
    # a sleeve's small squeezed tip: large share of a small piece, but few px
    assert checks.score_grid(_grid(310, n=18700))["ok"]


def test_print_field_reports_the_spot():
    g = 64
    u, v = np.meshgrid(np.linspace(0, 1, g), np.linspace(0, 1, g))
    m = np.dstack([u * 100, v * 100]).astype(np.float32)
    h = w = 120
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    uv = np.dstack([xx / (w - 1), yy / (h - 1)]).astype(np.float32)
    uv[60:110, 60:110, 0] = 60 / (w - 1) + (xx[60:110, 60:110] - 60) / (w - 1) * 0.1  # crushed 10x across
    on = np.ones((h, w), bool)
    pr = checks.print_field(m, uv, on)
    assert pr["warp_spot_px"] > 1000
