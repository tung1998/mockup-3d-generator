"""wavy_seams / flatten_seams must not take a smooth curve for a wave (da6b54's 3 px collar, 2026-12-08: a plain
Gaussian of the seam's course pulls a curve inwards by ~sigma^2 / 2R, so every bend was flagged and the harness pared
the band)."""
import numpy as np

from fullprint import pixels


def _neck(wave: float = 0.0) -> np.ndarray:
    h, w = 260, 320
    lab = np.zeros((h, w), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    F = pixels.label_value("F")
    C = pixels.label_value("collar")
    lab[20:250, 10:310] = F
    ang = np.arctan2(yy - 40, xx - 160)
    r = np.hypot(yy - 40, xx - 160)
    inner = 70 + wave * np.sin(ang * 14)  # a U neck of radius 70: the collar 4 px wide below it
    lab[r < inner] = 0
    lab[(r >= inner) & (r < inner + 4) & (lab > 0)] = C
    lab[:20] = 0
    return lab


def test_smooth_curve_is_not_wavy():
    lab = _neck()
    assert pixels.wavy_seams(lab).sum() == 0
    flat = pixels.flatten_seams(lab)
    C = pixels.label_value("collar")
    assert (flat == C).sum() >= 0.9 * (lab == C).sum()


def test_waves_still_flagged():
    assert pixels.wavy_seams(_neck(wave=4.0)).sum() > 20
