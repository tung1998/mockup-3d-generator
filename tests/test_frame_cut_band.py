"""Round 18 (gen0018, hoodie back view, hem cut off by the photo's frame): even_bands measured the hem's width in
the middle from its two ends' free edges (the free edge lies outside the photo) and cut a diagonal strip of B
through it - three parts, the hem's fit covered 40 % of it. And step 1's check failed a white photo that lines up
(the edge ECC did not converge on a paisley print over the whole garment) although the step accepts it through its
fallbacks."""
import cv2
import numpy as np

from fullprint import checks, pixels
from fullprint.steps import normalize


def _hem_cut_by_frame():
    v = {k: pixels.label_value(k) for k in ("B", "hem")}
    lab = np.zeros((220, 400), np.int32)
    lab[0:150, 40:360] = v["B"]
    lab[150:220, 100:300] = v["hem"]           # the middle: down to the frame
    lab[120:190, 40:100] = v["hem"]            # the ends rise round the sides, a free edge below them
    lab[120:190, 300:360] = v["hem"]
    lab[120:150, 100:300] = v["B"]
    return lab, v


def test_band_cut_by_the_frame_is_not_evened():
    lab, v = _hem_cut_by_frame()
    out = pixels.even_bands(lab)
    n, _ = cv2.connectedComponents((out == v["hem"]).astype(np.uint8))
    assert n == 2  # still one hem
    assert (out[200:220, 100:300] == v["hem"]).all()  # nothing taken where the frame cuts it
    assert not pixels.uneven_bands(lab)[150:220, 170:230].any()  # not judged where the frame cuts it


def test_white_check_takes_the_steps_fallbacks(monkeypatch):
    img = np.full((120, 160, 3), 200, np.uint8)
    img[30:90, 40:120] = (40, 60, 160)
    white = img.copy()
    white[30:90, 40:120] = 235
    monkeypatch.setattr(normalize, "align", lambda a, b, **k: (False, None, {"cc": 0.0, "error": "not converge"}))
    monkeypatch.setattr(normalize, "align_silhouette", lambda a, b, **k: (False, None, {}))
    monkeypatch.setattr(normalize, "align_backdrop", lambda a, b, **k: (True, None, {"backdrop_cc": 0.99}))
    c = checks.white_check(img, white)
    assert c["aligned"] and not any("không khớp vị trí" in i for i in c["issues"])
