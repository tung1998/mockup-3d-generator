"""A hoodie's front under its hood (the person, 2026-12-08): the neckline sits inside the hood, out of sight; the
hood's edge is no seam. A lattice that pinned the template's neckline on the hood's edge drew the neck out as wide
as that edge (rows under it pulled up along its slant) and still scored 97-100: the hood_neck check fails it."""
import numpy as np

from fullprint import checks, printfile

COLS, ROWS = 30, 38
# the tee template's front piece (print-templates/tee/spec.json), box fractions
BOX = (2636, 1880, 3336, 3952)
POLY = np.array([
    [3453, 2575], [3498, 2993], [3470, 3257], [3414, 3444], [3415, 5012], [4057, 5032], [5191, 5015],
    [5190, 3423], [5129, 3206], [5108, 2942], [5145, 2570], [4650, 2468], [4642, 2580], [4567, 2737],
    [4491, 2803], [4322, 2853], [4149, 2822], [4065, 2765], [3972, 2619], [3950, 2468]], np.float64)
SEAM = (POLY - BOX[:2]) / BOX[2:]
K = 0.3  # template px -> photo px


def _lattice(widen=0.0):
    """The template laid straight (photo = template x K); `widen` spreads the top rows (above the armpits) out from
    the middle, most at the neck - as a neckline pinned on a wide hood edge does."""
    st = printfile.grid_st(COLS, ROWS)
    P = st * np.array(BOX[2:]) * K
    cx = P[:, 0].mean()
    top = np.clip((0.35 - st[:, 1]) / 0.2, 0, 1)  # the neck points at 0.15, the armpits at 0.4
    P[:, 0] = cx + (P[:, 0] - cx) * (1 + widen * top)
    return P


def _mask():
    h, w = int(BOX[3] * K) + 2, int(BOX[2] * K) + 2
    m = np.zeros((h, w), np.uint8)
    import cv2
    cv2.fillPoly(m, [np.rint(SEAM * np.array(BOX[2:]) * K).astype(np.int32)], 1)
    return m.astype(bool)


def test_neck_at_its_own_width_passes():
    hn = checks.hood_neck(_lattice(), COLS, ROWS, SEAM, BOX[2:])
    assert abs(hn["wide"] - 1.0) < 0.05
    c = checks.grid_check(_lattice(), COLS, ROWS, _mask(), SEAM, body=True, hood=True, box_wh=BOX[2:])
    assert not any("hood_neck" in i for i in c["issues"])


def test_neck_drawn_out_to_the_hood_edge_fails():
    c = checks.grid_check(_lattice(1.0), COLS, ROWS, _mask(), SEAM, body=True, hood=True, box_wh=BOX[2:])
    assert c["hood_neck"]["wide"] > checks.HOOD_NECK_WIDE
    assert any("hood_neck" in i for i in c["issues"])
    s = checks.score_grid(c)
    assert not s["ok"] and any("hood_neck" in i for i in s["issues"])


def test_not_measured_without_a_hood():
    c = checks.grid_check(_lattice(1.0), COLS, ROWS, _mask(), SEAM, body=True, box_wh=BOX[2:])
    assert "hood_neck" not in c
