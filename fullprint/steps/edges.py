"""Edge check of the `_co` mask on pixels (0đ, ~1 s): what the AI review does not see.

The AI review scored job e650 10/10 with a white rim and spurs along the hem, so the edge is measured here
instead. Each pixel next to the edge is compared with the garment and the surroundings right beside it, all in
% of the outline length:
- fringe:    garment-coloured pixels 1-3px outside the mask: a white rim once the garment is recoloured dark
- uncovered: garment-like pieces 4-25px outside that start at the edge: fabric the mask left out
- bleed:     pixels 3-5px inside that are clearly the surroundings: colour on skin / background
- jagged:    pixels that differ from the outline smoothed at sigma 2px: spurs and staircases. Not where the mask
             is soft (a matte) more than 4px out: there the binary outline is not what shows, the matte is
             (hair lying on the shoulders, job 6b35: the AI layer's matte_edge)
Where garment and surroundings look alike (white on white) nothing is counted: a rim there is invisible anyway.
Measure on the background as exported (decontaminated), so the numbers are what the seller sees."""
import cv2
import numpy as np
from PIL import Image

LIMIT = 3.0  # % of the outline per metric; the cleaned sample jobs measure 0-2.7, the uncleaned 10-14


def _local_mean(img: np.ndarray, where: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    w = cv2.GaussianBlur(where.astype(np.float32), (0, 0), sigma)
    s = cv2.GaussianBlur(img * where[..., None], (0, 0), sigma)
    return s / np.maximum(w, 1e-6)[..., None], w > 0.02


def measure(background: Image.Image, alpha: np.ndarray) -> tuple[dict, dict]:
    lab = cv2.cvtColor(np.asarray(background.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    solid = (alpha > 127).astype(np.uint8)
    core = cv2.erode(solid, np.ones((15, 15), np.uint8)).astype(bool)
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = max(1, sum(len(c) for c in contours))
    if core.sum() < 1000:
        return {"error": "mask too small"}, {}
    out_dist = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    in_dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    # Each edge pixel is compared with the garment and the surroundings right next to it (local means of a
    # ring 6-14px inside / outside): a shaded sleeve is judged against its own shade, not the lit chest.
    g_ref, g_ok = _local_mean(lab, (in_dist > 6) & (in_dist <= 14), 10)
    o_ref, o_ok = _local_mean(lab, (out_dist > 6) & (out_dist <= 30), 10)
    d_g, d_o = np.linalg.norm(lab - g_ref, axis=2), np.linalg.norm(lab - o_ref, axis=2)
    sure = g_ok & o_ok & (np.linalg.norm(g_ref - o_ref, axis=2) > 25)  # garment and surroundings tell apart
    garment_like = sure & (d_g < 0.5 * d_o)
    other_like = sure & (d_o < 0.5 * d_g)

    fringe = (out_dist > 0) & (out_dist <= 3) & garment_like & (alpha < 128)
    cand = ((out_dist > 3) & (out_dist <= 25) & garment_like).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand)
    near_edge = np.bincount(labels[(cand > 0) & (out_dist <= 5)], minlength=n)
    at_limit = np.bincount(labels[(cand > 0) & (out_dist > 23)], minlength=n)
    # a missed piece of fabric starts at the edge and ends before 25px; a wall of the same colour runs on
    keep = (near_edge > 0) & (stats[:, cv2.CC_STAT_AREA] >= 30) & (at_limit < 0.3 * np.maximum(near_edge, 1))
    keep[0] = False
    uncovered = keep[labels]
    # the outer 2px are the photo's own blended edge pixels (the mask is spread over them on purpose)
    bleed = (in_dist > 2) & (in_dist <= 5) & other_like
    smooth = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 2.0) > 0.5
    jagged = smooth ^ solid.astype(bool)
    matte = ((alpha > 0) & (out_dist > 4)).astype(np.uint8)
    jagged &= ~cv2.dilate(matte, np.ones((9, 9), np.uint8)).astype(bool)

    ring = np.zeros_like(solid)
    cv2.drawContours(ring, contours, -1, 1, 1)
    ring = ring.astype(bool)
    near = lambda m, r: cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)  # noqa: E731
    pct = lambda m, r: round(100 * float((ring & near(m, r)).sum()) / perimeter, 2)  # noqa: E731
    metrics = {"fringe": pct(fringe, 3), "uncovered": pct(uncovered, 5), "bleed": pct(bleed, 3),
               "jagged": pct(jagged, 1), "outline_px": perimeter}
    return metrics, {"fringe": fringe, "uncovered": uncovered, "bleed": bleed, "jagged": jagged}


def crop_sheet(background: Image.Image, alpha: np.ndarray, defects: dict, k: int = 4,
               half: int = 70) -> Image.Image | None:
    """The `k` worst spots: top row recoloured #151515 as the seller sees it, bottom row with the defects painted
    (fringe red, uncovered yellow, bleed cyan, jagged magenta)."""
    rgb = np.asarray(background.convert("RGB"), np.float32)
    a = (alpha.astype(np.float32) / 255)[..., None]
    shown = (rgb * (1 - a) + np.array([21, 21, 21], np.float32) * a).astype(np.uint8)
    painted = shown.copy()
    for name, color in (("uncovered", (255, 220, 0)), ("fringe", (255, 0, 0)), ("bleed", (0, 230, 255)),
                        ("jagged", (255, 0, 255))):
        painted[defects[name]] = color
    any_defect = np.zeros(alpha.shape, np.float32)
    for m in defects.values():
        any_defect += m
    score = cv2.boxFilter(any_defect, -1, (2 * half, 2 * half), normalize=False)
    h, w = alpha.shape
    tiles = []
    for _ in range(k):
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[y, x] <= 0:
            break
        box = (max(0, x - half), max(0, y - half), min(w, x + half), min(h, y + half))
        score[max(0, y - 2 * half):y + 2 * half, max(0, x - 2 * half):x + 2 * half] = 0
        tiles.append([Image.fromarray(img).crop(box).resize((300, 300), Image.NEAREST) for img in (shown, painted)])
    if not tiles:
        return None
    sheet = Image.new("RGB", (300 * len(tiles), 600), "white")
    for i, (top, bottom) in enumerate(tiles):
        sheet.paste(top, (300 * i, 0))
        sheet.paste(bottom, (300 * i, 300))
    return sheet


def spots(defect: np.ndarray, k: int = 3, half: int = 70) -> list[list[int]]:
    """Where a defect is worst: up to `k` boxes [x1, y1, x2, y2], 0-1000 over the photo, worst first."""
    score = cv2.boxFilter(defect.astype(np.float32), -1, (2 * half, 2 * half), normalize=False)
    h, w = defect.shape
    out = []
    for _ in range(k):
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[y, x] < 5:  # a few stray pixels are no place to point at
            break
        out.append([round(1000 * max(0, x - half) / w), round(1000 * max(0, y - half) / h),
                    round(1000 * min(w, x + half) / w), round(1000 * min(h, y + half) / h)])
        score[max(0, y - 2 * half):y + 2 * half, max(0, x - 2 * half):x + 2 * half] = 0
    return out


def check_edges(background: Image.Image, alpha: np.ndarray, limit: float = LIMIT) -> tuple[dict, Image.Image | None]:
    """(result, crop sheet). result: the 4 metrics, ok when all are under `limit`, the failing ones and where
    each failing one is worst (`spots`, for the job's summary)."""
    metrics, defects = measure(background, alpha)
    if "error" in metrics:
        return {**metrics, "ok": False, "failed": []}, None
    failed = [k for k in ("fringe", "uncovered", "bleed", "jagged") if metrics[k] >= limit]
    return ({**metrics, "limit": limit, "ok": not failed, "failed": failed,
             "spots": {k: spots(defects[k]) for k in failed}}, crop_sheet(background, alpha, defects))
