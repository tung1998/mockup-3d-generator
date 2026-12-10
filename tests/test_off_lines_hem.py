import numpy as np

from fullprint.layers import NAMES
from fullprint.seamlines import off_lines

F = NAMES.index("F") + 1
L = NAMES.index("L") + 1


def _two_pieces():
    lab = np.zeros((80, 100), np.uint8)
    lab[5:75, 5:40] = F
    lab[5:75, 40:95] = L
    return lab


def test_a_hem_stitch_inside_one_piece_is_not_a_seam_to_judge_the_border_by():
    lab = _two_pieces()
    lines = np.zeros_like(lab)
    lines[40, 46:94] = 255  # the sleeve's hem stitching, starting just past the F / L seam
    assert not off_lines(lab, lines).any()


def test_a_border_beside_its_traced_seam_is_still_flagged():
    lab = _two_pieces()
    lines = np.zeros_like(lab)
    lines[5:75, 46] = 255  # the armhole stitches, 6 px from where the border was drawn
    assert off_lines(lab, lines).sum() > 30


R = NAMES.index("R") + 1


def _three_pieces():
    # F on top, L bottom-left, R bottom-right: three pieces meet at (50, 50)
    lab = np.zeros((110, 110), np.uint8)
    lab[5:50, 5:105] = F
    lab[50:105, 5:50] = L
    lab[50:105, 50:105] = R
    return lab


def test_a_border_past_the_end_of_a_traced_line_is_not_judged():
    """gen0023 cuff/F, gen0011 cuff/hem: the traced F / L seam stops at the three-piece corner; the L / R border
    running on from there has no stitch along it and must not count as off the line."""
    lab = _three_pieces()
    lines = np.zeros_like(lab)
    lines[50, 12:46] = 255  # stitches along F / L only, ending 4 px before the corner
    assert not off_lines(lab, lines)[52:80, 45:55].any()


def test_a_border_off_a_line_that_runs_past_it_is_still_flagged():
    lab = _three_pieces()
    lines = np.zeros_like(lab)
    lines[57, 12:46] = 255  # the F / L stitches 7 px below the drawn border, running the whole way
    assert off_lines(lab, lines)[45:56, 15:40].sum() > 20
