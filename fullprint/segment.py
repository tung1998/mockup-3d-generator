"""Step 1 helpers: the garment vs the background (GrabCut, as PhotoCraft's Select Subject: a seed from the backdrop
and the subject box, refined by GrabCut, the largest part kept, holes filled) and the shading of the garment as
two maps, shadow (multiply) and highlight (screen), for any garment colour."""
import cv2
import numpy as np

from fullprint.template import backdrop, polygon_mask


def skin(rgb: np.ndarray) -> np.ndarray:
    """Skin-coloured pixels: in LAB a warm, moderately saturated tone whose yellow (b*) is not far
    below its red (a*): a red / brick garment (a* well above b*) is not skin."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    m = ((lum > 35) & (a >= 4) & (a <= 30) & (b >= 6) & (b <= 40) & (b >= 0.75 * a)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m > 0


def garment(rgb: np.ndarray, rect=None, include: list | None = None, exclude: list | None = None,
            exclude_skin: bool = True, scale: float = 0.5, iterations: int = 6, seeds: list | None = None,
            band: float | None = None) -> np.ndarray:
    """The garment mask, 0..1 float (a soft 1-2 px edge). `rect` [x, y, w, h]: the garment is inside it (default:
    everything that is not the backdrop); `include` / `exclude`: polygons that are surely garment / surely not
    (strokes of the editor); skin (face, hands) is background unless `exclude_skin` is off. `seeds`: rough piece
    outlines (an AI's): deeper than `band` / 3 px inside them garment, farther than `band` outside them
    background, GrabCut decides the band between (so a busy background far from the garment never leaks in)."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    back = backdrop(lab).astype(np.uint8)
    seed = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    seed[back > 0] = cv2.GC_PR_BGD  # near the subject a shadowed fold can look like the backdrop: GrabCut decides
    seed[cv2.erode(back, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_BGD
    if rect is not None:
        x, y, rw, rh = (int(round(v)) for v in rect)
        outside = np.ones((h, w), bool)
        outside[max(y, 0):max(y + rh, 0), max(x, 0):max(x + rw, 0)] = False
        seed[outside] = cv2.GC_BGD
    if exclude_skin:  # the skin's core is surely not garment, its 2 px rim is GrabCut's call (no cloth strip lost)
        sk = skin(rgb).astype(np.uint8)
        core = cv2.erode(sk, np.ones((5, 5), np.uint8)) > 0
        seed[(sk > 0) & (seed != cv2.GC_BGD)] = cv2.GC_PR_BGD
        seed[core] = cv2.GC_BGD
    if seeds:
        band = int(round(band or max(w, h) * 0.03))
        inner = max(int(round(band / 3)), 2)  # the outline is trusted this close: a light garment on a light wall
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
        ki = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inner + 1, 2 * inner + 1))
        union = np.zeros((h, w), np.uint8)
        for poly in seeds:
            union = np.maximum(union, (polygon_mask(poly, (w, h), aa=False) > 0).astype(np.uint8))
        seed[(union > 0) & (seed == cv2.GC_PR_BGD)] = cv2.GC_PR_FGD
        seed[(union == 0) & (seed == cv2.GC_PR_FGD)] = cv2.GC_PR_BGD
        seed[cv2.dilate(union, k) == 0] = cv2.GC_BGD
        seed[(cv2.erode(union, ki) > 0) & (seed != cv2.GC_BGD)] = cv2.GC_FGD
    for poly in exclude or []:
        seed[polygon_mask(poly, (w, h), aa=False) > 0] = cv2.GC_BGD
    for poly in include or []:
        seed[polygon_mask(poly, (w, h), aa=False) > 0] = cv2.GC_FGD
    if not (seed == cv2.GC_PR_FGD).any() and not (seed == cv2.GC_FGD).any():
        raise ValueError("nothing left to segment: the box / strokes exclude everything")
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(seed, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    hard_bg = mask == cv2.GC_BGD  # skin, strokes, outside the box: never garment, not even as a filled hole
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.setRNGSeed(0)  # GrabCut's k-means is random: the same photo, the same map
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    no_fill = hard_bg.copy()
    if exclude_skin:  # skin-coloured pixels are never garment (a hand on the body: its rim, not only its core)
        sk = cv2.resize(skin(rgb).astype(np.uint8), (fg.shape[1], fg.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        fg[sk] = 0
        no_fill |= sk
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n > 1:  # the largest part, and the parts at least a tenth of it (a detached sleeve); specks dropped
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.nonzero(areas >= areas.max() * 0.1)[0]
        fg = np.isin(labels, keep).astype(np.uint8)
    # holes (not touching the border) are filled: a dark fold GrabCut missed; not a hole holding skin / a stroke
    outside = cv2.floodFill(fg.copy() * 255, None, (0, 0), 255)[1] > 0
    n, labels = cv2.connectedComponents((~outside).astype(np.uint8) & (1 - fg), connectivity=4)
    if n > 1:
        bad = np.unique(labels[no_fill & (labels > 0)])
        fill = (labels > 0) & ~np.isin(labels, bad)
        fg = np.maximum(fg, fill.astype(np.uint8))
    fg[hard_bg] = 0
    fg = cv2.resize(cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 0.7), (w, h), interpolation=cv2.INTER_LINEAR)
    fg = np.clip((fg - 0.5) * 1.6 + 0.5, 0, 1)
    if rect is not None or exclude:  # exact cuts stay exact at full size
        full = np.ones((h, w), np.float32)
        if rect is not None:
            full = np.zeros((h, w), np.float32)
            full[max(y, 0):max(y + rh, 0), max(x, 0):max(x + rw, 0)] = 1
        for poly in exclude or []:
            full = np.minimum(full, 1 - polygon_mask(poly, (w, h)))
        fg = np.minimum(fg, full)
    return fg


def shading(rgb: np.ndarray, garment_mask: np.ndarray, strength: float = 1.0,
            base_percentile: float = 99.0, sheen: float = 0.3) -> tuple[np.ndarray, np.ndarray, dict]:
    """(shadow, highlight, info), read like the 2D mockups' `_sh` layer (mockgen/shading.photo_shadow):
    shadow = luminance / the lit fabric level (its `base_percentile`, the brightest cloth), so every fold and
    bit of texture darkens the new colour by as much as it darkens the photo; highlight lifts only the brightest
    fabric a little toward white (`sheen`, the cloth's sheen). render._lit gives c·s·(1-h) + h, the same as the
    2D layer. A 70th-percentile base (the old default) flattened the brighter 30% of the garment to 1 and screened
    white over it: the folds faded and the print looked washed out."""
    lum = luminance_of(rgb)
    core = cv2.erode((garment_mask > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    sel = core if core.any() else garment_mask > 0.5
    if not sel.any():
        raise ValueError("no garment pixels: run segment first")
    base = max(float(np.percentile(lum[sel], base_percentile)), 0.25)
    s = np.clip(lum / base, 0, 1)
    shadow = np.clip(1 + (s - 1) * strength, 0, 1)
    mid = float(np.median(shadow[sel]))
    highlight = sheen * 0.5 * np.clip((shadow - mid) / max(1 - mid, 1e-3), 0, 1)
    info = {"base_lightness": round(base, 4), "base_rgb": np.median(rgb[sel], 0).round().astype(int).tolist(),
            "shadow_min": round(float(shadow[sel].min()), 3), "shadow_median": round(mid, 3),
            "highlight_max": round(float(highlight[sel].max()), 3)}
    return shadow.astype(np.float32), highlight.astype(np.float32), info


def luminance_of(rgb: np.ndarray) -> np.ndarray:
    """Rec.601 luma 0..1 (what the 2D `_sh` layer reads)."""
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255


def occluder_mask(rgb: np.ndarray, polygons: list, garment_mask: np.ndarray | None = None) -> np.ndarray:
    """What is really in front of the garment inside rough `polygons` (an AI's): skin, and thin detail that is not
    cloth (a chain, a pendant: far from its 11 px median), a little grown. 0/1 uint8. A solid region the AI drew
    around a necklace keeps its cloth."""
    h, w = rgb.shape[:2]
    out = np.zeros((h, w), np.uint8)
    if not polygons:
        return out
    region = np.zeros((h, w), np.uint8)
    for poly in polygons:
        region = np.maximum(region, (polygon_mask(poly, (w, h), aa=False) > 0).astype(np.uint8))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detail = cv2.absdiff(gray, cv2.medianBlur(gray, 11)) > 28
    detail = cv2.morphologyEx(detail.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    hit = (detail > 0) | skin(rgb)
    out = (hit & (region > 0)).astype(np.uint8)
    return cv2.dilate(out, np.ones((3, 3), np.uint8))
