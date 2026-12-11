"""A hood hanging down a back lies OVER it: the back's edge along the hood is the hood's edge, not the neckline (the
person, 2026-12-11: "mũ che đi chứ có phải đường may đâu, kéo như thế thì hỏng bét"). Pinned as the neckline, the
template's shoulders were pulled up into the hood's V tips (gen0059 B: score 0, a 10.9k px squeezed spot). Freed
(printfile.HOOD_BACK_FREE), the neckline lies hidden under the hood. Runs on the local data when it is there."""
import os

import pytest

ROOT = "/Users/buithanhtung/mockup-generate-fullprint/jobs/aop"
TID = "gen0059a75e75"


@pytest.mark.skipif(not os.path.exists(f"{ROOT}/templates/{TID}/labels.png"), reason="local mockup data not here")
def test_a_back_under_a_hood_is_not_pinned_on_the_hood_edge():
    from fullprint import printfile
    from fullprint.service import Service
    s = Service(ROOT)
    t, _ = s._load(TID)
    if next((x for x in t.layers if x.piece == "B"), None) is None or getattr(
            next(x for x in t.layers if x.piece == "B"), "printGrid", None):
        pytest.skip("B has a saved grid: not the machine fit")
    got = {}
    base = printfile.HOOD_BACK_FREE
    try:
        for on in (False, True):
            printfile.HOOD_BACK_FREE = on
            c = s.grid_check(TID, "B")
            got[on] = (c["print"].get("warp_spot_px") or 0, c["verdict"]["score"])
    finally:
        printfile.HOOD_BACK_FREE = base
    assert got[True][0] < 0.6 * got[False][0], got  # the squeezed spot round the hood's V: 10.9k -> 5.3k px
    assert got[True][1] >= got[False][1], got


@pytest.mark.skipif(not os.path.exists(f"{ROOT}/templates/{TID}/labels.png"), reason="local mockup data not here")
def test_an_arm_hanging_along_the_side_does_not_put_the_armpit_at_the_hem():
    """The arms hang close along gen0059's sides: the sleeves touch B down to the hem, the hood's V made the neck scale
    long, so the armpit sat 50 px over the hem corner and the template's side below it fanned into that corner
    (rows r20-r35; row_even 1.5, score 11). printfile.ARMPIT_LOW places such an armpit by the template's share."""
    from fullprint import printfile
    from fullprint.service import Service
    s = Service(ROOT)
    t, _ = s._load(TID)
    b = next((x for x in t.layers if x.piece == "B"), None)
    if b is None or getattr(b, "printGrid", None):
        pytest.skip("B has a saved grid: not the machine fit")
    got = {}
    base = printfile.ARMPIT_LOW
    try:
        for v in (0, 0.7):
            printfile.ARMPIT_LOW = v
            c = s.grid_check(TID, "B")
            got[v] = (c["row_even"]["ratio"], c["verdict"]["score"])
    finally:
        printfile.ARMPIT_LOW = base
    assert got[0][0] > 1.3 and got[0.7][0] < 1.15, got
    assert got[0.7][1] >= 95, got
