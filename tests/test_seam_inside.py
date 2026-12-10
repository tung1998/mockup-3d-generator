"""A traced stitch running deep inside the body piece, in from the outline (round 34, gen0034: the sleeve cap painted
as F above the shoulder fold; its seam ran inside F, split 98, the fit's left side 41 px off). pixels.seam_inside
flags it and the piece fails the split at any count; hem topstitching parallel to the outline does not."""
import numpy as np

from fullprint import checks, pixels
from fullprint.layers import NAMES

F = NAMES.index("F") + 1


def _body():
    lab = np.zeros((400, 400), np.uint8)
    lab[50:350, 50:350] = F
    return lab


def test_a_seam_running_in_from_the_outline_is_flagged():
    lab, lines = _body(), np.zeros((400, 400), np.uint8)
    for i in range(60):  # from 3 px inside the left outline diagonally into the body
        lines[80 + i, 53 + i] = 255
    m = pixels.seam_inside(lab, lines)
    assert m.sum() > 30


def test_topstitch_along_the_hem_is_not():
    lab, lines = _body(), np.zeros((400, 400), np.uint8)
    lines[335, 70:330] = 255  # 15 px above the hem, along it
    assert not pixels.seam_inside(lab, lines).any()


def test_a_seam_inside_fails_the_piece():
    c = {"flagged_px": 60, "pieces": {"F": {"px": 90000, "border": 1200, "flagged": 60,
                                            "by_kind": {"seam_inside": 60}}}}
    out = checks.score_split(c, 90000)
    assert not out["ok"] and out["pieces"]["F"]["score"] <= checks.SPLIT_HARD_CAP
