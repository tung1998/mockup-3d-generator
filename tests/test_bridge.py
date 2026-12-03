import numpy as np

from fullprint.pixels import bridge_labels


def test_thin_cut_is_bridged_wide_gap_is_not():
    lab = np.zeros((80, 80), np.uint8)
    lab[10:70, 10:70] = 1
    lab[10:70, 30:34] = 0      # a 4 px necklace cutting the piece in two
    lab[10:70, 50:65] = 0      # a 15 px arm: stays a gap
    lab[10:70, 65:70] = 2
    out = bridge_labels(lab)
    assert (out[12:68, 30:34] == 1).all()  # the rows on the outline stay a notch
    assert (out[30:50, 52:63] == 0).all()
    assert (out[lab > 0] == lab[lab > 0]).all()
