"""A patch pocket painted too big (gen0023, 69f8: rounded corners, the body's band above it, past the kangaroo
openings): its true edge stitches lie 20-40 px inside the label. seamlines.guide ignores stitches deep inside a pocket
(its topstitching), so no check judged the pocket's border and the split scored 96."""
import cv2
import numpy as np

from fullprint import pixels
from fullprint.layers import NAMES


def _maps(grow, photo=None):
    lab = np.zeros((400, 400), np.uint8)
    lab[40:360, 40:360] = NAMES.index("F") + 1
    lines = np.zeros_like(lab)
    cv2.rectangle(lines, (120, 200), (280, 320), 255, 1)  # the pocket's edge stitches
    lab[200 - grow:320 + grow, 120 - grow:280 + grow] = NAMES.index("pocket") + 1
    return pixels.patch_off(lab, lines, photo)


def _photo(fold=None):
    photo = np.full((400, 400, 3), 220, np.uint8)  # flat white cloth
    if fold is not None:  # the opening's folded edge: a shadow line where the pocket ends
        cv2.rectangle(photo, (120 - fold, 200 - fold), (280 + fold, 320 + fold), (150, 150, 150), 2)
    return photo


def test_pocket_too_big_on_flat_cloth_is_flagged_with_the_photo():
    assert _maps(25, _photo()).sum() > 400


def test_pocket_ending_on_its_opening_fold_is_not_flagged():
    # a kangaroo opening: bound edge with its cover stitch 20 px inside; the border on the fold is right (gen0026)
    assert _maps(20, _photo(fold=20)).sum() < 40


def test_pocket_too_big_for_its_stitches_is_flagged():
    assert _maps(25).sum() > 400


def test_pocket_on_its_stitches_is_not_flagged():
    assert _maps(3).sum() == 0
