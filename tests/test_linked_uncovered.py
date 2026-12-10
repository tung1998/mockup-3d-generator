import numpy as np

from fullprint.pixels import linked_uncovered
from fullprint.quality import measure_template


def _scene(dark_gap: bool):
    """A white shirt over a beige wall; a white patch 4-14 px below its hem, joined to it by white cloth or cut off
    by a dark band (the jeans' waistband shadow under an untucked shirt)."""
    photo = np.full((140, 140, 3), (200, 175, 140), np.uint8)
    photo[10:70, 10:130] = 228
    photo[70:84, 40:90] = 228
    if dark_gap:
        photo[70:74, 40:90] = (60, 62, 72)
    lab = np.zeros((140, 140), np.uint8)
    lab[10:70, 10:130] = 1
    return photo, lab


def _uncovered(dark_gap):
    photo, lab = _scene(dark_gap)
    garment = (lab > 0).astype(np.float32)
    _, d = measure_template(photo, lab, garment)
    return d["uncovered"], linked_uncovered(d["uncovered"], d["fringe"], garment)


def test_cloth_left_out_joined_to_the_shirt_stays_flagged():
    raw, kept = _uncovered(False)
    assert raw.sum() > 100
    assert kept.sum() == raw.sum()


def test_a_light_patch_behind_a_dark_band_is_not_cloth_left_out():
    raw, kept = _uncovered(True)
    assert raw.sum() > 100
    assert kept.sum() == 0
