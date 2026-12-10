"""The rows under a body's neckline pulled up in the middle (the person, gen0023 / dfe2: F42 tall up to the collar,
where a front view's short shoulders should squeeze the rows ABOVE the neck's bottom)."""
import numpy as np

from fullprint import checks, printfile

COLS, ROWS = 20, 20


def _seam():
    """A body's outline in box fractions with a U neckline dipping to t = 0.2 in the middle."""
    s = np.linspace(0.3, 0.7, 21)
    neck = np.c_[s, 0.2 * np.sin(np.pi * (s - 0.3) / 0.4)]
    return np.r_[[[0.0, 0.0], [0.3, 0.0]], neck, [[0.7, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]


def _lattice(pull_px=0.0):
    """A 400 x 400 px body; rows within 0.12 under the neck's bottom bowed up in the middle by pull_px."""
    st = printfile.grid_st(COLS, ROWS)
    P = st * 400.0 + 50.0
    t = st[:, 1]
    band = np.clip(1 - np.abs(t - 0.28) / 0.08, 0, 1)
    mid = np.exp(-((st[:, 0] - 0.5) / 0.15) ** 2)
    P[:, 1] -= pull_px * band * mid
    return P


def _mask():
    m = np.zeros((500, 500), bool)
    m[50:451, 50:451] = True
    return m


def test_level_rows_pass():
    c = checks.grid_check(_lattice(0), COLS, ROWS, _mask(), _seam(), body=True)
    assert c["neck_pull"]["share"] < checks.NECK_PULL_FAIL
    assert not any("neck_pull" in i for i in c["issues"])


def test_rows_pulled_up_under_the_neck_fail():
    c = checks.grid_check(_lattice(40), COLS, ROWS, _mask(), _seam(), body=True)
    assert c["neck_pull"]["share"] > checks.NECK_PULL_FAIL
    assert any("neck_pull" in i for i in c["issues"])
    s = checks.score_grid(c)
    assert not s["ok"] and s["score"] < 90


def test_not_measured_off_the_body():
    c = checks.grid_check(_lattice(40), COLS, ROWS, _mask(), _seam())  # a sleeve / band: no neckline
    assert "neck_pull" not in c


def test_level_cut_squeezes_the_shoulder_above_the_neck_row():
    """The template's shoulder + armhole run from y 0 to 100, the neck's bottom at y 40 (40% down); on the photo
    the run reaches the level row through the neck's bottom after 15% of its length (a short, turned-away
    shoulder): the template's y 40 lands there, not at 40% of the length."""
    tgt = np.c_[np.zeros(101), np.arange(101.0)]
    t = np.linspace(0, 1, 101)
    h = (t - 0.15) * 100  # + = below the level row
    a = printfile._level_cut(h, t, tgt, 40.0)
    y = printfile._along(tgt, a)[:, 1]
    assert abs(y[15] - 40) < 1.5
    assert np.all(np.diff(y) >= -1e-9)  # still in order
    # the same run read from the armpit up (the other side) comes out the same
    a2 = printfile._level_cut(h[::-1], 1 - t[::-1], tgt[::-1], 40.0)
    assert np.allclose(printfile._along(tgt[::-1], a2)[:, 1][::-1], y, atol=1.5)


def test_front_rows_sagging_round_the_neck_fail():
    """A front's rows just under the neckline sagging into a U round it (striped design 2026-12-09, gen0029 / dfe27:
    the stripes hug the collar) while the chest's rows lie level."""
    c = checks.grid_check(_lattice(-40), COLS, ROWS, _mask(), _seam(), body=True, front=True)
    assert c["neck_pull"]["share"] < -checks.NECK_SAG_FAIL
    assert any("neck_sag" in i for i in c["issues"])
    s = checks.score_grid(c)
    assert not s["ok"] and s["score"] < 90


def test_a_back_or_level_front_is_not_flagged_as_sagging():
    back = checks.grid_check(_lattice(-40), COLS, ROWS, _mask(), _seam(), body=True)  # a back: a shallow neck
    assert not any("neck_sag" in i for i in back["issues"])
    level = checks.grid_check(_lattice(0), COLS, ROWS, _mask(), _seam(), body=True, front=True)
    assert not any("neck_sag" in i for i in level["issues"])


def test_armhole_laid_by_row_not_by_length(monkeypatch):
    """A front's armhole below the neck's bottom row: each photo point takes the template row through it (rows evenly
    down the middle from the neck's bottom to the armpits' row), not its share of the run's length - by length the
    armhole's rounded top took the rows under the neck down at the sides (neck_sag, 2026-12-09)."""
    monkeypatch.setattr(printfile, "ARMHOLE_ROW_STEP", 0.0)
    tgt = np.c_[np.zeros(101), np.arange(101.0)]  # template armhole run, y 0 -> 100; neck's bottom y 40, armpit y 100
    # photo run: a rounded top (most of its length above y 150), then straight down to the armpit's row at y 200
    top = np.c_[np.linspace(0, 60, 40), np.linspace(100, 150, 40)]
    low = np.c_[np.full(20, 60.0), np.linspace(151, 200, 20)]
    P = np.r_[top, low]
    tc = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    a = tc / tc[-1]  # by length
    h = P[:, 1] - 100  # all below the level row through the neck's bottom (photo y 100)
    nan = lambda x, y: np.full(len(x), np.nan)  # noqa: E731 - no first fit: evenly spaced rows only
    out = printfile._row_shares(a, P, h, tgt, 40.0, 100.0, nan, 30.0, np.array([0.0, 100.0]),
                                np.array([200.0, 200.0]), 100.0)
    i = int(np.argmin(np.abs(P[:, 1] - 150)))
    assert abs(out[i] - 0.70) < 0.02  # photo y 150 = halfway to the armpits' row = template y 70
    assert abs(a[i] - 0.70) > 0.05  # ... where the length put it elsewhere
    assert np.all(np.diff(out) >= -1e-9)


def test_row_shares_steps_clamped_to_the_length_steps():
    tgt = np.c_[np.zeros(101), np.arange(101.0)]
    P = np.c_[np.zeros(50), np.linspace(100, 200, 50)]
    a = np.linspace(0, 1, 50)
    nan = lambda x, y: np.full(len(x), np.nan)  # noqa: E731
    out = printfile._row_shares(a, P, P[:, 1] - 100, tgt, 40.0, 100.0, nan, 0.0, np.array([0.0, 1.0]),
                                np.array([110.0, 110.0]), 100.0)  # every row crowded into the first 10 px
    d, dl = np.diff(out), np.diff(a)
    k = printfile.ARMHOLE_ROW_STEP
    assert np.all(d <= dl * k + 1e-9) and np.all(d >= dl / k - 1e-9)
    assert abs(out[0] - a[0]) < 1e-9 and abs(out[-1] - a[-1]) < 1e-9


def _holed_mask(depth=0.2):
    """The 400 px body with its neck cut out: a U from x 0.3 to 0.7 down to `depth` of the height."""
    m = _mask()
    for x in range(50, 451):
        s = (x - 50) / 400
        if 0.3 < s < 0.7:
            m[50:50 + int(400 * depth * np.sin(np.pi * (s - 0.3) / 0.4)), x] = False
    return m


def _winged(px):
    """Rows beside the neck (above its bottom at t 0.2) rising toward the outer ends by px at the box's sides."""
    st = printfile.grid_st(COLS, ROWS)
    P = st * 400.0 + 50.0
    beside = st[:, 1] < 0.19
    P[beside, 1] -= px * np.abs(st[beside, 0] - 0.5) * 2
    return P


def test_shoulder_rows_rising_to_the_shoulder_fail_on_a_front():
    """A gull wing round the collar (striped design 2026-12-09, dfe27 / cfe0): the shoulder rows rise from the neck to
    the shoulder's tip while the chest's row lies level."""
    c = checks.grid_check(_winged(60), COLS, ROWS, _holed_mask(), _seam(), body=True, front=True)
    assert c["shoulder_wing"]["share"] > checks.SHOULDER_WING_FAIL
    assert any("shoulder_wing" in i for i in c["issues"])
    assert not checks.score_grid(c)["ok"]


def test_level_or_sloping_down_shoulder_rows_pass():
    for px in (0, -40):  # level, or sloping down with the shoulders
        c = checks.grid_check(_winged(px), COLS, ROWS, _holed_mask(), _seam(), body=True, front=True)
        assert (c.get("shoulder_wing") or {}).get("share", 0) <= checks.SHOULDER_WING_FAIL
        assert not any("shoulder_wing" in i for i in c["issues"])
    back = checks.grid_check(_winged(60), COLS, ROWS, _holed_mask(), _seam(), body=True)  # a back: not measured
    assert "shoulder_wing" not in back


def test_shoulder_part_laid_by_row_when_asked(monkeypatch):
    """SHOULDER_BY_ROW: the run's part above the level row also by row (grid_auto tries it on a front: a gull wing
    round the collar on dfe27 / 9129, 2026-12-09); off, that part keeps its shares by length."""
    monkeypatch.setattr(printfile, "ARMHOLE_ROW_STEP", 0.0)
    tgt = np.c_[np.zeros(101), np.arange(101.0)]  # neck end y 0 -> neck's bottom y 40 -> armpit y 100
    P = np.c_[np.zeros(60), np.linspace(20, 200, 60)]  # photo: level row through y 100, armpits' row at y 200
    a = np.linspace(0, 1, 60)
    nan = lambda x, y: np.full(len(x), np.nan)  # noqa: E731
    args = (P, P[:, 1] - 100, tgt, 40.0, 100.0, nan, 0.0, np.array([0.0, 1.0]), np.array([200.0, 200.0]), 100.0)
    i = int(np.argmin(np.abs(P[:, 1] - 60)))  # 40 px above the level row = 0.4 of a row step of 100 px per 60 y
    monkeypatch.setattr(printfile, "SHOULDER_BY_ROW", 0.0)
    off = printfile._row_shares(a, *args)
    monkeypatch.setattr(printfile, "SHOULDER_BY_ROW", 1.0)
    on = printfile._row_shares(a, *args)
    assert abs(off[i] - a[i]) < 1e-9
    assert abs(on[i] - 0.16) < 0.02  # template y 40 - 0.4 * 60 = 16
    assert np.all(np.diff(on) >= -1e-9)


def _drooped(drop_px=40.0):
    """Level rows; the rows under the neck drop toward the LEFT end only (a sloping shoulder seen from the front),
    over their first quarter: no bow in the middle."""
    st = printfile.grid_st(COLS, ROWS)
    P = st * 400.0 + 50.0
    band = np.clip(1 - np.abs(st[:, 1] - 0.28) / 0.08, 0, 1)
    P[:, 1] += drop_px * band * np.clip(1 - st[:, 0] / 0.25, 0, 1)
    return P


def test_a_shoulder_dropping_at_one_end_is_no_pull():
    """gen0040 F (the person's level grid, 2026-12-10): F40 tilted down to the left with the shoulder; against the
    end-to-end chord the level middle read as a 22 px pull and the piece scored 52."""
    c = checks.grid_check(_drooped(), COLS, ROWS, _mask(), _seam(), body=True, front=True)
    assert c["neck_pull"]["share"] < checks.NECK_PULL_FAIL
    assert not any("neck_pull" in i or "neck_sag" in i for i in c["issues"])


def _side_under_sleeve():
    """The body's left side hidden under a sleeve hanging over it from y 150 to 420: the piece's visible edge lies
    14 px in from the template's side seam there."""
    m = _mask()
    m[150:420, 50:64] = False
    under = np.zeros_like(m)
    under[140:430, 20:64] = True  # the sleeve's px (no traced stitch near them)
    return m, under


def test_a_side_seam_under_a_hanging_sleeve_is_not_off():
    m, under = _side_under_sleeve()
    c = checks.grid_check(_lattice(0), COLS, ROWS, m, _seam(), body=True)
    assert c["sides"]["run"]["median_px"] > checks.RUN_FAIL  # read as off without the sleeve known
    c = checks.grid_check(_lattice(0), COLS, ROWS, m, _seam(), body=True, under=under)
    assert c["sides"].get("run", {}).get("median_px", 0) <= checks.RUN_FAIL


def test_under_front_keeps_px_near_traced_stitches():
    lab = np.zeros((100, 100), np.uint8)
    lab[:, 50:] = 2  # a sleeve
    lines = np.zeros_like(lab)
    lines[:, 52] = 255  # an armhole's stitches along its edge
    u = checks.under_front(lab, lines, [2])
    assert not u[:, 50:52 + checks.UNDER_FAR].any() and u[:, 52 + checks.UNDER_FAR + 1:].all()
