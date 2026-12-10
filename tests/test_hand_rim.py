"""A hand in front of a sleeve (gen0027 L, the person's own split, 77): the outline follows the fingers - sharp gaps
between them, a 1-2 px skin / cloth blend - and lone 1 px steps on a curved seam are rounding. None is a map fault."""
import numpy as np

from fullprint import pixels
from fullprint.layers import NAMES

L = NAMES.index("L") + 1
F = NAMES.index("F") + 1
SKIN = (205, 140, 110)


def _scene():
    h, w = 120, 160
    photo = np.full((h, w, 3), 120, np.uint8)  # grey wall
    lab = np.zeros((h, w), np.uint8)
    lab[10:110, 20:140] = L
    photo[lab > 0] = 235
    # two fingers over the sleeve's lower edge, a sharp V gap between them: the gap's sleeve px is a 2 px tooth
    for x0 in (40, 66):
        lab[70:110, x0:x0 + 24] = 0
        photo[70:110, x0:x0 + 24] = SKIN
    lab[70:74, 64:66] = L  # the sleeve showing in the narrow gap between the fingers
    photo[70:74, 64:66] = 235
    return photo, lab


def test_hand_rim_covers_the_fingers_edge_only():
    photo, lab = _scene()
    rim = pixels.hand_rim(lab, photo)
    assert rim[72, 65] and rim[69, 50]  # in the finger gap, on the sleeve right above a finger
    assert not rim[40, 100] and not rim[10, 100]  # mid sleeve, the outline on the wall


def test_finger_gap_not_flagged_as_tooth():
    photo, lab = _scene()
    g = (lab > 0).astype(np.float32)
    maps = pixels.defect_maps(photo, lab, g)
    near = pixels.hand_rim(lab, photo)
    for k in ("nick", "ragged", "jagged"):
        assert not (maps[k] & near).any(), k
    # the same tooth against the wall is still a fault
    lab2 = lab.copy()
    photo2 = photo.copy()
    photo2[photo2[..., 0] == SKIN[0]] = 120
    maps2 = pixels.defect_maps(photo2, lab2, g)
    assert any(maps2[k][66:80, 60:70].any() for k in ("nick", "ragged", "jagged"))


def test_lone_step_on_a_seam_is_rounding_a_tooth_is_not():
    lab = np.zeros((100, 100), np.uint8)
    lab[5:95, 5:95] = F
    lab[5:95, 50:95] = L
    one = lab.copy()
    one[40, 50] = F  # a 1 px step
    r1 = pixels._clusters(pixels.ragged_seams(one), pixels.RAGGED_SEAM_MIN)
    assert not r1.any()
    tooth = lab.copy()
    tooth[40:46, 50:54] = F  # a 6 x 4 px tooth
    r2 = pixels._clusters(pixels.ragged_seams(tooth), pixels.RAGGED_SEAM_MIN)
    assert r2.any()
