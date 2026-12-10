"""A piece / piece border drawn 15-40 px beside its traced stitches (round 35, gen0035: the F/L armhole 20-30 px off
its twin stitching for ~160 px, split 99; off_seam only judges within 15 px). seamlines.far_lines flags it, the
piece fails the split; a border on its stitches, or a line ending near a border at a slant, is not flagged."""
import numpy as np

from fullprint import checks, pixels, seamlines
from fullprint.layers import NAMES

F, L = NAMES.index("F") + 1, NAMES.index("L") + 1


def _map(border_x: int):
    lab = np.zeros((400, 400), np.uint8)
    lab[40:360, 40:360] = F
    lab[40:360, border_x:360] = L
    lines = np.zeros((400, 400), np.uint8)
    lines[60:340, 200] = 255  # the armhole's stitch, straight down
    return lab, lines


def test_a_border_25px_beside_its_stitch_is_flagged():
    lab, lines = _map(225)
    m = seamlines.far_lines(lab, lines)
    assert m.sum() > 100


def test_a_border_on_its_stitch_is_not():
    lab, lines = _map(201)
    assert not seamlines.far_lines(lab, lines).any()


def test_a_line_ending_at_a_slant_is_not():
    lab = np.zeros((400, 400), np.uint8)
    lab[40:360, 40:360] = F
    lab[40:360, 225:360] = L
    lines = np.zeros((400, 400), np.uint8)
    for i in range(120):  # a seam ending near the border, running away from it
        lines[300 + i // 6, 100 + i] = 255
    assert not seamlines.far_lines(lab, lines).any()


def test_defect_maps_and_split_fail_on_it():
    lab, lines = _map(225)
    photo = np.full((400, 400, 3), 235, np.uint8)
    photo[lab == 0] = (60, 120, 50)
    maps = pixels.defect_maps(photo, lab, lab > 0, lines=lines)
    assert maps["seam_far"].sum() > 100
    c = {"flagged_px": 150, "pieces": {"F": {"px": 60000, "border": 1200, "flagged": 150,
                                            "by_kind": {"seam_far": 150}}}}
    assert not checks.score_split(c, 60000)["pieces"]["F"]["ok"]
