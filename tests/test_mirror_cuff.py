"""Round 14 (gen0014, arms folded across the chest): a sleeve printed mirrored scored 100 (the flip measure only
compares a pixel with the piece's own usual turn), the sleeve pairing picked the mirrored way, and the cuff on the
R forearm (lying on the photo's right) was named cuffL."""
import numpy as np

from fullprint import checks, printfile
from fullprint.layers import split_cuffs


def _edge(a, b, k=10):
    t = np.linspace(0, 1, k, endpoint=False)[:, None]
    return np.asarray(a, float) + t * (np.asarray(b, float) - a)


def test_mirrored_print_flagged():
    g = 32
    u, v = np.meshgrid(np.linspace(0, 100, g), np.linspace(0, 100, g))
    m = np.stack([u, v], -1).astype(np.float32)  # piece uv -> canvas px, as is
    h = w = 60
    ys, xs = np.mgrid[0:h, 0:w]
    on = np.ones((h, w), bool)
    good = np.stack([xs / (w - 1), ys / (h - 1)], -1)
    bad = np.stack([1 - xs / (w - 1), ys / (h - 1)], -1)  # the sides swapped
    pg, pb = checks.print_field(m, good, on), checks.print_field(m, bad, on)
    assert not pg["mirrored"] and pb["mirrored"]
    assert pb["flip_px"] == 0  # the old measure saw nothing
    base = {"coverage": 1.0, "seam_to_edge_px": {"median": 0, "p90": 0}}
    assert checks.score_grid({**base, "print": pg})["ok"]
    s = checks.score_grid({**base, "print": pb})
    assert not s["ok"] and s["score"] < 90


def test_sleeve_sides_never_mirrored():
    # a sleeve whose armhole's higher end is not the shoulder tip (an arm folded across the body)
    loop = np.r_[_edge((0, 0), (10, 8)), _edge((10, 8), (10, 28)), _edge((10, 28), (0, 20)), _edge((0, 20), (0, 0))]
    parts_t = (np.array([[0, 0], [10, 0.]]), np.array([[0, 0], [0, 20.]]), np.array([[0, 20], [10, 20.]]),
               np.array([[10, 0], [10, 20.]]))
    n = len(loop)
    for xy, arm, cuff in ((loop, (0, 10), (20, 10)), (loop[::-1], (n - 10, 10), (10, 10))):
        out = printfile._segment_targets(xy, xy.copy(), parts_t, arm, cuff, vis=(0.0, 0.5))
        assert printfile._turn(out) * printfile._turn(xy) > 0


def test_short_seam_off_fails():
    # round 15 (gen0015): the neckline 8 px off over ~100 px, every 45° sector still ~3 px -> F 100
    pts = np.c_[np.arange(2000.0), np.zeros(2000)]
    d = np.ones(2000)
    d[900:1000] = 8.0
    run = checks.worst_run(d, pts)
    assert run["median_px"] == 8.0
    c = {"coverage": 1.0, "seam_to_edge_px": {"median": 1, "p90": 3},
         "sides": {"top": {"median_px": 3.0}, "run": run}, "print": {"piece_px": 1000, "flip_px": 0, "tear_px": 0}}
    assert not checks.score_grid(c)["ok"]
    # a seam lost under an arm (far and uneven) is not measured
    d2 = np.ones(2000)
    d2[900:1000] = np.linspace(5, 40, 100)
    r2 = checks.worst_run(d2, pts)
    assert r2 is None or r2["median_px"] <= checks.RUN_FAIL


def test_agent_run_reports_scores(tmp_path):
    from fullprint.agent import AgentRun

    class Svc:
        def _dir(self, tid):
            return tmp_path

        def step_score(self, tid, step):
            return {"score": 0, "ok": False, "pieces": {"F": {"score": 0, "ok": False}, "R": {"score": 100, "ok": True}}}

    s = AgentRun(Svc(), "x", {}, steps=["grid"])._scores(("fit",))
    assert s["fit"] == {"score": 0, "ok": False, "failing": {"F": 0}}


def test_tee_hem_row_spans_the_body():
    from fullprint import gridref
    spec = {"kind": "tee", "canvas": [12000, 6000], "pieces": {"front": {"box": [2636, 1880, 3336, 3952], "polygon": [
        [3453, 2575], [3498, 2993], [3470, 3257], [3414, 3444], [3415, 5012], [4057, 5032], [5191, 5015],
        [5190, 3423], [5129, 3206], [5108, 2942], [5145, 2570], [4650, 2468], [4642, 2580], [4567, 2737],
        [4491, 2803], [4322, 2853], [4149, 2822], [4065, 2765], [3972, 2619], [3950, 2468]]}}}
    hem = [f for f in gridref.layout_facts(spec, "front") if "last row" in f]
    assert hem
    a, b = hem[0].split("last row is ")[1].split(":")[0].split("..")
    assert a != b  # the whole width of the body, not its lowest point alone


def test_band_grid_never_mirrored():
    # a cuff whose sleeve lies below it (an arm raised behind the head, gen0016): sewn edge under the free one
    mask = np.zeros((120, 200), np.uint8)
    mask[40:52, 30:170] = 1
    other = np.zeros_like(mask)
    other[52:100, 30:170] = 1
    for m, o in ((mask, other), (mask[::-1].copy(), other[::-1].copy())):
        g = printfile.band_grid(m, o, 24, 4, "top", 1.0, True)
        ref = printfile._lattice_turn(printfile.grid_st(24, 4), 24, 4)
        assert printfile._lattice_turn(g, 24, 4) * ref > 0


def test_body_cut_by_an_arm_is_one_shape():
    # rounds 14 / 17: a forearm across the body cut F in two; outline_of kept one part, the other printed nothing
    import cv2

    from fullprint.auto import join_parts
    lab = np.zeros((200, 200), np.int32)
    lab[30:190, 40:160] = 1  # F
    lab[90:120, 20:180] = 3  # an arm across it
    lab[20:40, 80:120] = 5   # a collar at the top: not bridged over
    m = (lab == 1).astype(np.uint8)
    out = join_parts(m, lab, [5])
    n, _ = cv2.connectedComponents(out)
    assert n == 2  # one part (+ background)
    assert out[100, 100] and not out[30, 100] or out[30, 100] == m[30, 100]
    assert (out[20:30, 80:120] == 0).all()  # the collar's px stay out


def test_join_parts_over_a_thick_bare_forearm():
    # round 22: a bare forearm (not garment, ~110 px) across the front: the 61 px closing of the silhouette left the
    # gap open, so nothing was joined and the belly printed nothing (coverage 0.53)
    import cv2
    from fullprint.auto import join_parts
    lab = np.zeros((400, 300), np.int32)
    lab[30:390, 60:240] = 1  # F
    lab[150:260, 0:300] = 0  # a bare forearm across it, wider than the body
    m = (lab == 1).astype(np.uint8)
    out = join_parts(m, lab)
    n, _ = cv2.connectedComponents(out)
    assert n == 2 and out[200, 150]
    assert not out[200, 10] and not out[200, 290]  # not bridged outside the body's width


def test_cuff_named_by_its_sleeve():
    lab = np.zeros((100, 200), np.int32)
    lab[40:60, 20:150] = 3  # R forearm across the body, reaching the photo's right half
    lab[40:60, 150:170] = 5  # its cuff, on the right half (where the L sleeve usually is)
    lab[10:90, 185:200] = 2  # L sleeve at the photo's right edge, not touching the cuff
    pieces = [{"piece": "L", "label": 2}, {"piece": "R", "label": 3}, {"piece": "cuff", "label": 5}]
    names = [p["piece"] for p in split_cuffs(lab, pieces)]
    assert "cuffR" in names and "cuffL" not in names
