"""Both cuffs share the label `cuff`: a long thin one and a short wide one (seen slanting into a pocket). Judged as
one band (one median width, one seam length) the wide one was flagged `uneven` though its width only follows the view
(gen0026, 41 px); each band is now judged on its own."""
import numpy as np

from fullprint import pixels
from fullprint.layers import NAMES


def _lab():
    lab = np.zeros((300, 400), np.uint8)
    sleeve = NAMES.index("L") + 1
    cuff = NAMES.index("cuff") + 1
    lab[20:60, 20:380] = sleeve  # a sleeve with a long thin cuff below it
    lab[60:72, 20:380] = cuff
    lab[150:230, 100:200] = sleeve  # a sleeve with a short wide cuff, its width changing (perspective)
    for x in range(200, 250):
        lab[150:150 + 40 + (x - 200), x] = cuff
    return lab


def test_a_short_wide_cuff_is_not_judged_with_the_other():
    lab = _lab()
    assert pixels.uneven_bands(lab)[150:260, 195:255].sum() == 0


def test_even_bands_leaves_a_clean_map():
    lab = _lab()
    assert (pixels.even_bands(lab) == lab).all()
