"""The white wall seen through a gap narrower than the arm beside it (round 32, gen0032 F/R): cloth_out /
uncovered took it for white cloth left out, because the not-garment px 6-16 px out were the arm's skin. The scene's
backdrop colour, read along the photo's frame, now tells it; cloth of its own colour in the same gap still flags."""
import numpy as np

from fullprint import pixels

WALL, SHIRT, SKIN = (245, 244, 246), (200, 196, 199), (190, 125, 95)


def _scene(gap_colour):
    h, w = 300, 300
    photo = np.zeros((h, w, 3), np.uint8)
    photo[:] = WALL
    lab = np.zeros((h, w), np.uint8)
    lab[40:260, 150:260] = 1  # the body
    photo[40:260, 150:260] = SHIRT
    photo[60:260, 100:144] = SKIN  # a hanging arm, 6 px off the body
    photo[60:260, 144:150] = gap_colour  # the gap between them
    return lab, photo


def test_the_wall_in_a_narrow_gap_is_not_cloth_left_out():
    lab, photo = _scene(WALL)
    gap = np.zeros(lab.shape, bool)
    gap[60:260, 144:150] = True
    assert not (pixels.cloth_left_out(lab, photo) & gap).any()  # the old code flagged the whole gap
    assert (pixels.backdrop_like(lab, photo) & gap).sum() > 0.9 * gap.sum()


def test_cloth_left_out_in_the_gap_still_flags():
    lab, photo = _scene(SHIRT)
    gap = np.zeros(lab.shape, bool)
    gap[70:250, 144:150] = True
    assert (pixels.cloth_left_out(lab, photo) & gap).sum() > 0.5 * gap.sum()
    assert not (pixels.scene_backdrop(lab, photo) & gap).any()
