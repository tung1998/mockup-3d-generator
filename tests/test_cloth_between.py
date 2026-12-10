"""Cloth in shadow between the fingers of a hand on the hip, left out of the piece (gen0037, 2026-12-10)."""
import numpy as np

from fullprint import pixels
from fullprint.layers import NAMES

F = NAMES.index("F") + 1
CHARCOAL, WHITE, SKIN, GREY, SHADOW = (42, 40, 42), (235, 235, 236), (215, 155, 135), (150, 148, 150), (50, 48, 50)


def _hand(gap=GREY):
    """A white front on a charcoal wall, three fingers lying over its right edge, `gap` between them."""
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = CHARCOAL
    img[:, :100] = WHITE
    lab = np.zeros((200, 200), np.uint8)
    lab[:, :100] = F
    for y in (60, 90, 120):  # fingers from the wrist (right) onto the shirt
        img[y:y + 16, 80:175] = SKIN
        lab[y:y + 16, 80:100] = 0
    for y in (76, 106):  # between two fingers: the shirt's grey shadow, then the dark deep gap
        img[y:y + 14, 100:125] = gap
        img[y:y + 14, 125:140] = SHADOW
        img[y:y + 14, 140:175] = SKIN
    return lab, img


def test_grey_cloth_between_fingers_is_left_out():
    lab, img = _hand()
    m = pixels.cloth_between(lab, img)
    assert m[76:90, 100:125].mean() > 0.9 and m[106:120, 100:125].mean() > 0.9
    # and the step 2 check counts it (cloth_out): on the old code only 6 px off the outline with a tinted outside
    assert pixels.cloth_left_out(lab, img)[76:90, 100:125].mean() > 0.9


def test_the_harness_puts_it_back():
    lab, img = _hand()
    out = pixels.harness(lab, img)
    assert (out[76:90, 100:125] == F).mean() > 0.8


def test_the_wall_seen_between_the_fingers_stays_out():
    lab, img = _hand(gap=CHARCOAL)
    assert not pixels.cloth_between(lab, img)[76:90, 100:125].any()
    lab, img = _hand(gap=(150, 120, 100))  # warm: hair, not the white cloth's neutral shadow
    assert not pixels.cloth_between(lab, img)[76:90, 100:125].any()
