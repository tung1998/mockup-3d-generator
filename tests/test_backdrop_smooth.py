"""fringe / uncovered took smooth background (bokeh as light as a white sleeve, gen0013 R; flat grey wall in a hem
corner beside dark jeans, gen0017 hem) for cloth left out, and off_edge flagged a white collar on a white wall where
no border position passes (gen0019). 2026-12-08, agent_feedback b8522c6b1a / a55852b845."""
import numpy as np

from fullprint import pixels


def _scene(patch_texture: float):
    rng = np.random.default_rng(0)
    h, w = 120, 200
    lab = np.zeros((h, w), np.uint8)
    lab[:, :100] = pixels.label_value("F")
    photo = np.full((h, w), 70.0)  # a dark backdrop
    photo[:, :100] = 236 + rng.normal(0, 4, (h, 100))  # white cloth with its weave
    photo[40:80, 100:112] = 228 + rng.normal(0, patch_texture, (40, 12))  # a light patch beside the sleeve
    return lab, np.clip(np.dstack([photo] * 3), 0, 255).astype(np.uint8)


def test_smooth_light_patch_is_backdrop():
    lab, photo = _scene(0.0)
    assert pixels.backdrop_like(lab, photo)[45:75, 101:107].mean() > 0.9


def test_textured_patch_stays_cloth():
    lab, photo = _scene(4.0)
    assert pixels.backdrop_like(lab, photo)[45:75, 101:107].mean() < 0.1


def test_same_tone_white_on_white():
    rng = np.random.default_rng(1)
    lab = np.zeros((100, 160), np.uint8)
    lab[:, :80] = pixels.label_value("F")
    photo = np.clip(np.dstack([np.full((100, 160), 238.0) + rng.normal(0, 1.5, (100, 160))] * 3), 0, 255)
    photo[:, 78:80] -= 8  # the cloth's faint grey rim
    st = pixels.same_tone(lab, photo.astype(np.uint8))
    assert st[20:80, 75:85].all()
