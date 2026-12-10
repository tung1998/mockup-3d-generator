import numpy as np

from fullprint import checks
from fullprint.auto import outline_of
from fullprint.layers import NAMES

COLLAR = NAMES.index("collar") + 1
CUFF = NAMES.index("cuff") + 1
F = NAMES.index("F") + 1


def test_a_thin_rib_band_keeps_its_outline():
    """da6b54: a collar 2-5 px wide (411 px) broke up under the 3x3 opening and was dropped from the template."""
    m = np.zeros((200, 300), np.uint8)
    m[50:53, 20:180] = 1  # 3 px x 160 px
    for x in range(20, 180, 25):
        m[52, x:x + 4] = 0  # 2 px necks every 25 px: the 3x3 opening cuts it into ~70 px bits
    assert outline_of(m, 385) is not None


def test_a_speck_is_still_too_small():
    m = np.zeros((200, 300), np.uint8)
    m[50:53, 20:40] = 1
    assert outline_of(m, 385) is None


def test_a_painted_piece_missing_from_the_template_is_reported():
    lab = np.zeros((100, 100), np.uint8)
    lab[10:90, 10:90] = F
    lab[5:9, 20:80] = COLLAR
    lab[90:95, 10:40] = CUFF
    assert checks.missing_pieces(lab, ["F", "cuffL"]) == ["collar"]
    assert checks.missing_pieces(lab, ["F", "collar", "cuffR"]) == []


def test_a_harness_step_may_not_pare_a_band_away():
    from fullprint.pixels import keep_bands
    before = np.zeros((60, 100), np.uint8)
    before[10:50, 10:90] = F
    before[7:10, 20:80] = COLLAR  # 180 px
    after = before.copy()
    after[7:9, 20:80] = F  # a step pared it to 60 px
    out = keep_bands(before, after)
    assert int((out == COLLAR).sum()) == 180
    small = before.copy()
    small[7, 20:30] = F  # a 10 px trim is fine
    assert (keep_bands(before, small) == small).all()


def test_a_rib_band_has_a_lower_floor_than_a_body_piece():
    from fullprint.auto import piece_min_area
    assert piece_min_area("collar", 600, 804) < 300 < piece_min_area("F", 600, 804)
    assert piece_min_area("cuffL", 600, 804) == piece_min_area("collar", 600, 804)
