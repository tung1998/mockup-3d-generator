"""Fingertips / nails resting on a white shirt, painted as the piece: on the white garment image they are pale (S ~50,
under skin()'s bar) but warm (R-B 40-70) while the cloth is neutral. skin_in caught 182 of ~4.4k such px (round 24,
gen0024); warm_in flags them, not the 1-2 px blend of the outline with skin beside it."""
import numpy as np

from fullprint import pixels


def _scene():
    h, w = 160, 200
    photo = np.full((h, w, 3), 200, np.uint8)  # neutral white-grey cloth
    lab = np.zeros((h, w), np.int32)
    lab[:, 60:] = 1  # the piece; x < 60 is outside (skin / backdrop)
    photo[:, :60] = (180, 130, 110)  # skin outside
    return photo, lab


def test_a_painted_fingertip_is_flagged():
    photo, lab = _scene()
    photo[60:80, 60:90] = (215, 168, 158)  # a lit fingertip lying on the shirt, painted as F
    m = pixels.warm_in(lab, photo)
    assert m[60:80, 60:90].sum() > 400
    maps = pixels.defect_maps(photo, lab, (lab > 0).astype(np.float32), white=photo)
    assert maps["warm_in"][60:80, 60:90].sum() > 400


def test_harness_cuts_the_fingertip_out():
    photo, lab = _scene()
    photo[60:80, 60:90] = (215, 168, 158)
    out = pixels.harness(lab, photo)
    assert (out[62:78, 62:88] == 0).mean() > 0.9
    assert (out[100:150, 100:190] == 1).all()  # the cloth stays


def test_outline_blend_and_neutral_cloth_pass():
    photo, lab = _scene()
    photo[:, 60:62] = (200, 165, 150)  # the 2 px blend of the outline with the skin
    assert not pixels.warm_in(lab, photo).any()
    photo2, lab2 = _scene()
    assert not pixels.warm_in(lab2, photo2).any()
