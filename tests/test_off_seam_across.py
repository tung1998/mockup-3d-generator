"""off_seam judges a piece border only by a traced line that runs ALONG it: a line crossing the border (the L / R
seam running on past a cuff sewn across both, gen0014; a line turning a corner at a three-piece point, gen0017) is no
measure of where that border belongs (agent_feedback 42cdb03c71, c252b22c6a)."""
import numpy as np

from fullprint import seamlines


def _map(cuff_y: int = 70):
    lab = np.zeros((140, 140), np.uint8)
    lab[10:130, 10:70] = 3   # L
    lab[10:130, 70:130] = 4  # R
    lab[cuff_y:130, 10:130] = 6  # a cuff sewn across both
    return lab


def test_border_crossed_by_a_line_is_not_judged():
    lab = _map()
    lines = np.zeros_like(lab)
    lines[12:128, 69:71] = 255  # the L / R seam, traced on past the cuff's border (Codex drew it on)
    off = seamlines.off_lines(lab, lines)
    assert off[66:75, 40:100].sum() == 0


def test_border_off_a_line_along_it_still_flagged():
    lab = _map()
    lines = np.zeros_like(lab)
    lines[76:78, 12:128] = 255  # the cuff's stitching 6-7 px below the border
    off = seamlines.off_lines(lab, lines)
    assert off[66:75, 30:110].sum() > 40
