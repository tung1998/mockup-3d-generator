"""seam_far does not judge a cap's crown / brim border: the brim's rows of topstitching run 15-40 px beside it
(cap02q34 / cap03woman / cap04man brim 78-80 on the old code)."""
import numpy as np

from fullprint.layers import NAMES
from fullprint.seamlines import far_lines


def _scene(upper: str, lower: str):
    lab = np.zeros((200, 300), np.uint8)
    lab[20:100, 20:280] = NAMES.index(upper) + 1
    lab[100:180, 20:280] = NAMES.index(lower) + 1
    lines = np.zeros(lab.shape, np.uint8)
    lines[125:127, 30:270] = 255  # a stitch row 25 px below the border, all along it
    return lab, lines


def test_a_body_seam_beside_its_stitches_is_flagged():
    lab, lines = _scene("F", "L")
    assert far_lines(lab, lines).sum() > 60


def test_the_brim_topstitching_beside_the_crown_border_is_not():
    lab, lines = _scene("crown", "brim")
    assert far_lines(lab, lines).sum() == 0


def test_the_brim_rim_is_not_judged_against_the_underside_stitching():
    from fullprint.seamlines import off_lines
    lab, lines = _scene("brim", "brimunder")
    lines[:] = 0
    lines[106:108, 30:270] = 255  # a stitch row 6 px under the rim
    assert off_lines(lab, lines).sum() == 0
    lab2, _ = _scene("F", "L")
    assert off_lines(lab2, lines).sum() > 60
