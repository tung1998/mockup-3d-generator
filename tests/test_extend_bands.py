import numpy as np

from fullprint.layers import NAMES
from fullprint.seamlines import extend_bands

F = NAMES.index("F") + 1
C = NAMES.index("collar") + 1


def _garment():
    """A body with a neck opening at the top; the panel map shows only a sliver of the collar at its bottom."""
    lab = np.zeros((80, 80), np.uint8)
    lab[10:75, 5:75] = F
    lab[10:30, 25:55] = 0  # the neck opening
    lab[30:33, 35:42] = C
    lines = np.zeros_like(lab)
    lines[10:39, 17] = 255  # the collar's topstitching, 8 px round the opening, from outline to outline
    lines[10:39, 62] = 255
    lines[38, 17:63] = 255
    return lab, lines


def test_collar_sliver_grows_over_the_strip_the_traced_seam_closes():
    lab, lines = _garment()
    out = extend_bands(lab, lines)
    assert (out[30:37, 25:55] == C).all()
    assert (out[18:30, 19:24] == C).all()  # up the opening's sides (the tips, by the shoulder's outline, stay)
    assert (out[41:75, 5:75] == F).all()


def test_a_gap_in_the_trace_leaves_the_band_as_it_was():
    lab, lines = _garment()
    lines[38, 40:50] = 0
    assert (extend_bands(lab, lines) == lab).all()


def test_no_band_painted_no_band_made():
    lab, lines = _garment()
    lab[lab == C] = F
    assert (extend_bands(lab, lines) == lab).all()


def test_a_strip_along_the_shoulder_outline_is_not_collar():
    lab, lines = _garment()
    lab[10:12, 66:70] = C  # collar painted past its tip onto the shoulder
    lines[15, 63:75] = 255  # the shoulder seam, just inside the shoulder's outline
    out = extend_bands(lab, lines)
    assert (out[12:14, 64:75] == F).all()
