"""Step 3 measures: a sleeve's cuff run is only its own cuff, not the other arm's cuff lying over it (gen0014, folded
arms: L 100 -> 63 when R's cuff moved 8 px; agent_feedback 310eeaf8cd, 40b3c82aeb); a back's neckline under a hood
lying down over it is covered, not scored on the hood's edge (gen0013; 07576ed828)."""
import numpy as np

from fullprint import printfile
from fullprint.service import hood_cover


def test_other_sleeves_cuff_is_not_this_sleeves_cuff():
    lab = np.zeros((100, 100), np.uint8)
    lab[10:90, 10:40] = 3   # L
    lab[10:90, 60:90] = 4   # R
    lab[40:60, 40:60] = 6   # a cuff between them, sewn to R (touches R more)
    lab[40:60, 60:62] = 6
    lab[40:60, 38:40] = 3
    seen_by_l = printfile._own_cuffs(lab, 3, 4, 6)
    seen_by_r = printfile._own_cuffs(lab, 4, 3, 6)
    assert not (seen_by_l == 6).any() and (seen_by_l == printfile.CUFF_FOREIGN).sum() == (lab == 6).sum()
    assert (seen_by_r == lab).all()


def test_hood_covers_the_back_neckline_too():
    mask = np.zeros((80, 80), bool)
    mask[30:80, 10:70] = True
    hood = np.zeros_like(mask)
    hood[15:35, 20:60] = True
    hid, neck = hood_cover("B", hood, mask)
    assert hid is not None and hid.sum() == hood.sum() and not neck
    hid, neck = hood_cover("F", hood, mask)
    assert hid is not None and neck
    assert hood_cover("L", hood, mask) == (None, False)
