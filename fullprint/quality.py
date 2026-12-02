"""Quality of an AOP template's panel map, measured on pixels (0đ, ~1 s) so builds can be compared and the
automatic build can check itself.

Silhouette (fullprint/steps/edges.measure, the 2D mockups' edge check, % of the outline length), measured on the
ORIGINAL photo (a coloured garment tells apart from the wall; the white one often does not):
- fringe     garment-coloured px 1-3 px outside the garment: the ring of old cloth round a hand / at the edge
- uncovered  garment-like pieces 4-25 px outside that start at the edge: cloth left out (a crease gap)
- bleed      px 3-5 px inside that are clearly not the garment: skin or wall coloured over
- jagged     px that differ from the outline smoothed at sigma 2 px: staircases and spurs
Panels:
- specks     % of the garment in panel parts under 0.2% of the image (islands of the wrong panel)
- holes      % of the garment's bounding area that is unlabelled but enclosed by it (skin excluded)
score = 100 - weighted sum (fringe and uncovered count double: they show on every recolour)."""
import cv2
import numpy as np
from PIL import Image

from fullprint.segment import skin
from fullprint.steps.edges import crop_sheet, measure

WEIGHTS = {"fringe": 2.0, "uncovered": 2.0, "bleed": 1.0, "jagged": 1.0, "specks": 1.0, "holes": 1.0}


def panel_metrics(lab: np.ndarray, rgb: np.ndarray) -> dict:
    h, w = lab.shape
    g = lab > 0
    n_g = max(int(g.sum()), 1)
    speck = 0
    for v in np.unique(lab[g]):
        n, cc, stats, _ = cv2.connectedComponentsWithStats((lab == v).astype(np.uint8), connectivity=8)
        small = stats[1:, cv2.CC_STAT_AREA]
        if len(small) > 1:  # every part but the largest, if small
            speck += int(np.sort(small)[:-1][np.sort(small)[:-1] < 0.002 * h * w].sum())
    filled = g.astype(np.uint8).copy()
    ff = np.zeros((h + 2, w + 2), np.uint8)
    inv = (1 - filled).copy()
    cv2.floodFill(inv, ff, (0, 0), 0)  # what is left of the inverse: enclosed holes
    holes = (inv > 0) & ~skin(rgb)
    return {"specks": round(100 * speck / n_g, 3), "holes": round(100 * float(holes.sum()) / n_g, 3)}


def measure_template(original: np.ndarray, lab: np.ndarray, garment: np.ndarray) -> tuple[dict, dict]:
    """(metrics, defect masks). `original` the photo as uploaded (h, w, 3), `lab` the label map, `garment` 0..1."""
    h, w = lab.shape
    if original.shape[:2] != (h, w):
        original = cv2.resize(original, (w, h), interpolation=cv2.INTER_AREA)
    alpha = (np.clip(garment, 0, 1) * 255).astype(np.uint8)
    m, defects = measure(Image.fromarray(original), alpha)
    if "error" in m:
        return m, {}
    m.update(panel_metrics(lab, original))
    m["score"] = round(100 - sum(WEIGHTS[k] * m[k] for k in WEIGHTS), 2)
    return m, defects


def sheet(original: np.ndarray, garment: np.ndarray, defects: dict, k: int = 4) -> Image.Image | None:
    alpha = (np.clip(garment, 0, 1) * 255).astype(np.uint8)
    return crop_sheet(Image.fromarray(original), alpha, defects, k=k)


def worst_spots(defects: dict, shape, k: int = 8, half: int = 96) -> list[tuple[int, int, int, int]]:
    """Up to `k` boxes (x0, y0, x1, y1, photo px) where the silhouette defects are densest, worst first."""
    h, w = shape
    acc = np.zeros((h, w), np.float32)
    for name in ("fringe", "uncovered", "bleed", "jagged"):
        if name in defects:
            acc += defects[name].astype(np.float32) * WEIGHTS[name]
    score = cv2.boxFilter(acc, -1, (2 * half, 2 * half), normalize=False)
    out = []
    for _ in range(k):
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[y, x] < 8:
            break
        out.append((max(0, x - half), max(0, y - half), min(w, x + half), min(h, y + half)))
        score[max(0, y - 2 * half):y + 2 * half, max(0, x - 2 * half):x + 2 * half] = 0
    return out
