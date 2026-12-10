"""A collar's tip, where collar, body and none meet, rounds a little under any smoothing. `jagged` already left
such corners out; `ragged` flagged them, so every rebuild brought back the same px no edit could take away
(gen0027 collar 14 px, agent_feedback 6501c031fd). Clean straight seams meeting at a corner are not ragged."""
import numpy as np

from fullprint import pixels
from fullprint.layers import NAMES


def _lab():
    lab = np.zeros((200, 300), np.uint8)
    body, collar, sleeve = (NAMES.index(n) + 1 for n in ("F", "collar", "L"))
    lab[40:180, 40:260] = body
    lab[40:52, 100:200] = collar  # a thin band on the body's top edge: two tips where it meets the outline
    lab[80:180, 200:260] = sleeve  # a T where body, sleeve and none meet
    return lab


def test_a_pointed_band_tip_is_exempt_but_the_band_is_not():
    lab = np.zeros((200, 300), np.uint8)
    body, collar = (NAMES.index(n) + 1 for n in ("F", "collar"))
    lab[60:180, 40:260] = body
    for x in range(60, 240):  # a collar tapering to a point at its left end
        lab[60 - min(8, (x - 60) // 6 + 1):60, x] = collar
    tip = pixels.band_tip_zone(lab)
    assert tip[50:62, 58:70].any()
    assert not tip[50:62, 140:200].any()


def test_clean_corners_are_not_ragged():
    lab = _lab()
    photo = np.full(lab.shape + (3,), 230, np.uint8)
    maps = pixels.defect_maps(photo, lab, lab > 0)
    assert maps["ragged"].sum() == 0


def test_corners_are_what_old_code_flagged():
    lab = _lab()
    raw = pixels.ragged_seams(lab) | pixels._clusters(pixels.ragged_outline(lab))
    assert raw.sum() > 0  # the old measure flagged the corners
    assert (raw & ~pixels.junction_zone(lab)).sum() == 0
