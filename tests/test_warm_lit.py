import numpy as np

from fullprint.pixels import warm_lit


def _scene(cloth, outside):
    lab = np.zeros((40, 40), np.uint8)
    lab[:, :20] = 1
    photo = np.zeros((40, 40, 3), np.uint8)
    photo[:, :20] = cloth
    photo[:, 20:] = outside
    return lab, photo


def test_sunlit_skin_beside_white_cloth_is_not_cloth_left_out():
    lab, photo = _scene((247, 247, 249), (253, 238, 220))
    assert warm_lit(lab, photo)[:, 20:25].all()


def test_neutral_px_beside_white_cloth_still_counts():
    lab, photo = _scene((247, 247, 249), (244, 244, 245))
    assert not warm_lit(lab, photo).any()


def test_cloth_in_a_warm_shadow_beside_warm_cloth_still_counts():
    lab, photo = _scene((230, 215, 200), (235, 220, 200))
    assert not warm_lit(lab, photo).any()
