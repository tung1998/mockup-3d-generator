"""Step 1's check before a panel map takes the garment as the patch the white step changed, closed by 31 px. Arms
hanging close to the body leave a strip of backdrop the close bridged in (gen0029, a green park): 21k px of unchanged
green counted as "2.8% colour left", white 91 on a clean white sweat, and the agent ran step 1 again for nothing.
Unchanged px reached from outside the changed patch are not garment; a print left on it (enclosed) still counts."""
import numpy as np

from fullprint import checks


def _pair(print_left: bool):
    h, w = 400, 400
    green, yellow, white = (60, 140, 60), (220, 180, 40), (245, 245, 245)
    o = np.full((h, w, 3), green, np.uint8)
    o[60:400, 120:280] = yellow  # the body, cut by the frame below
    o[80:400, 90:112] = yellow  # an arm hanging 8 px off the body's side
    o[80:400, 288:310] = yellow
    wh = o.copy()
    wh[(o == yellow).all(2)] = white
    if print_left:
        wh[200:230, 180:220] = yellow  # a patch of print left, enclosed by white cloth
    return o, wh


def test_the_backdrop_between_arm_and_body_is_no_colour_left():
    o, wh = _pair(False)
    g = checks.changed_garment(o, wh)
    assert g is not None and not g[150:390, 113:119].any()  # the gap
    assert checks.white_check(o, wh)["colour_left"] < 0.002  # the old code: ~0.03, white 91


def test_a_print_left_still_counts():
    o, wh = _pair(True)
    assert checks.white_check(o, wh)["colour_left"] > 0.005
